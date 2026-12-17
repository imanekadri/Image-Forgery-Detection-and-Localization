from pathlib import Path
import json
import inspect
import os

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern, hog

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

try:
    import gradio as gr
except ImportError as exc:
    raise ImportError("Gradio is required. Run: pip install gradio") from exc


# ---------------------------------------------------------------------------
# Path Resolution (Works on Google Colab Drive OR Local Machine)
# ---------------------------------------------------------------------------
def resolve_clean_root() -> Path:
    env_root = os.environ.get("CLEAN_FIXED_ROOT")
    if env_root and Path(env_root).exists():
        return Path(env_root)
    colab_base = Path("/content/drive/MyDrive/Image-Forgery-Detection-and-Localization")
    if (colab_base / "results").exists():
        return colab_base
    if (colab_base / "Clean_Fixed_Version").exists():
        return colab_base / "Clean_Fixed_Version"
    local_root = Path(__file__).resolve().parent.parent
    return local_root


CLEAN_ROOT = resolve_clean_root()
TRAD_DIR = CLEAN_ROOT / "results" / "traditional_ml"
RESNET_REG_DIR = CLEAN_ROOT / "results" / "resnet_regularized"
RESNET_BASE_DIR = CLEAN_ROOT / "results" / "resnet"
ENS_DIR = CLEAN_ROOT / "results" / "ensemble"
UNET_LIGHT_DIR = CLEAN_ROOT / "results" / "unet_lightweight"
UNET_DIR = CLEAN_ROOT / "results" / "unet"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Exact Preprocessing Functions (Matched to Notebooks 04, 05, 06)
# ---------------------------------------------------------------------------
def extract_color_lbp(rgb_img: np.ndarray, size: int = 256) -> np.ndarray:
    resized = cv2.resize(rgb_img, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    ycc = cv2.cvtColor(resized, cv2.COLOR_RGB2YCrCb)
    feats = []
    for ch in (gray, ycc[:, :, 1], ycc[:, :, 2]):
        lbp = local_binary_pattern(ch, P=8, R=1, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-8)
        feats.append(hist)
    return np.concatenate(feats)


def extract_clean_hog(rgb_img: np.ndarray, size: int = 128) -> np.ndarray:
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    vec = hog(
        resized,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    )
    return vec.astype(np.float32)


def preprocess_rgb_reflect(rgb_arr: np.ndarray, target_size: int = 224) -> np.ndarray:
    h, w = rgb_arr.shape[:2]
    scale = target_size / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb_arr, (new_w, new_h), interpolation=interp)

    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    border_mode = (
        cv2.BORDER_REFLECT_101
        if min(new_h, new_w) > max(pad_top, pad_bottom, pad_left, pad_right)
        else cv2.BORDER_REPLICATE
    )
    return cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right, border_mode)


def resize_and_pad_pil(img: Image.Image, target_size: tuple[int, int] = (256, 256)):
    tw, th = target_size
    im = img.copy()
    im.thumbnail(target_size, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", target_size, color=(0, 0, 0))
    x = (tw - im.width) // 2
    y = (th - im.height) // 2
    canvas.paste(im, (x, y))
    return canvas, (im.width, im.height, x, y)


# ---------------------------------------------------------------------------
# Model Definitions (Matched to Notebooks 07c, 09, 09b)
# ---------------------------------------------------------------------------
class SepConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MobileNetV2UNet(nn.Module):
    def __init__(self):
        super().__init__()
        feats = models.mobilenet_v2(weights=None).features
        self.enc1 = feats[0:2]
        self.enc2 = feats[2:4]
        self.enc3 = feats[4:7]
        self.enc4 = feats[7:14]
        self.enc5 = feats[14:18]
        self.dec4 = SepConvBlock(320 + 96, 96)
        self.dec3 = SepConvBlock(96 + 32, 48)
        self.dec2 = SepConvBlock(48 + 24, 32)
        self.dec1 = SepConvBlock(32 + 16, 24)
        self.final = nn.Sequential(SepConvBlock(24, 16), nn.Conv2d(16, 1, kernel_size=1))

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        b = self.enc5(s4)
        d4 = self.dec4(torch.cat([F.interpolate(b, size=s4.shape[2:], mode="bilinear", align_corners=False), s4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=s3.shape[2:], mode="bilinear", align_corners=False), s3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[2:], mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[2:], mode="bilinear", align_corners=False), s1], dim=1))
        return self.final(F.interpolate(d1, size=x.shape[2:], mode="bilinear", align_corners=False))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base=64):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8, dropout=0.1)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16, dropout=0.2)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2); self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2); self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2); self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2); self.dec1 = DoubleConv(base * 2, base)
        self.output = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1)); d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.output(d1)


# ---------------------------------------------------------------------------
# Load Trained Pipeline Artifacts Once
# ---------------------------------------------------------------------------
def load_all_models():
    req = [
        TRAD_DIR / "models" / "best_lbp_svm.joblib",
        TRAD_DIR / "models" / "best_hog_svm.joblib",
        TRAD_DIR / "models" / "best_rf_combined.joblib",
        ENS_DIR / "stacking_ensemble.joblib",
        ENS_DIR / "ensemble_config.json",
    ]
    missing = [str(p) for p in req if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing trained model artifacts. Ensure Clean_Fixed_Version/results/ is accessible (Google Drive or local).\n"
            + "\n".join(missing)
        )

    lbp_bundle = joblib.load(TRAD_DIR / "models" / "best_lbp_svm.joblib")
    hog_bundle = joblib.load(TRAD_DIR / "models" / "best_hog_svm.joblib")
    rf_bundle = joblib.load(TRAD_DIR / "models" / "best_rf_combined.joblib")
    stack_bundle = joblib.load(ENS_DIR / "stacking_ensemble.joblib")
    ens_cfg = json.loads((ENS_DIR / "ensemble_config.json").read_text())

    # ResNet (07c preferred if available/configured, else 07)
    if (RESNET_REG_DIR / "best_resnet18_regularized.pth").is_file():
        res_ckpt = torch.load(RESNET_REG_DIR / "best_resnet18_regularized.pth", map_location=DEVICE, weights_only=False)
        drop_p, res_name = 0.5, "ResNet18 Regularized (07c)"
    else:
        res_ckpt = torch.load(RESNET_BASE_DIR / "best_resnet18_finetuned.pth", map_location=DEVICE, weights_only=False)
        drop_p, res_name = 0.3, "ResNet18 Baseline (07)"

    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Sequential(nn.Dropout(p=drop_p), nn.Linear(resnet.fc.in_features, 2))
    resnet.load_state_dict(res_ckpt["model_state_dict"])
    resnet.to(DEVICE).eval()

    norm_mean = res_ckpt.get("norm_mean", IMAGENET_MEAN)
    norm_std = res_ckpt.get("norm_std", IMAGENET_STD)
    res_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=norm_mean, std=norm_std)])

    # Localization U-Net (09b preferred, else 09)
    if (UNET_LIGHT_DIR / "best_unet_lightweight.pth").is_file():
        sum_p = UNET_LIGHT_DIR / "unet_lightweight_validation_summary.json"
        loc_thr = float(json.loads(sum_p.read_text())["best_threshold"]) if sum_p.is_file() else 0.45
        unet = MobileNetV2UNet().to(DEVICE)
        u_ckpt = torch.load(UNET_LIGHT_DIR / "best_unet_lightweight.pth", map_location=DEVICE, weights_only=False)
        loc_name = f"MobileNetV2-UNet (09b, thr={loc_thr:.2f})"
    elif (UNET_DIR / "best_unet.pth").is_file():
        sum_p = UNET_DIR / "unet_validation_summary.json"
        loc_thr = float(json.loads(sum_p.read_text())["best_threshold"]) if sum_p.is_file() else 0.50
        unet = UNet().to(DEVICE)
        u_ckpt = torch.load(UNET_DIR / "best_unet.pth", map_location=DEVICE, weights_only=False)
        loc_name = f"UNet-base64 (09, thr={loc_thr:.2f})"
    else:
        raise FileNotFoundError("Missing U-Net checkpoint in results/unet_lightweight/ or results/unet/.")

    unet.load_state_dict(u_ckpt["model_state_dict"])
    unet.eval()

    return {
        "lbp": lbp_bundle,
        "hog": hog_bundle,
        "rf": rf_bundle,
        "stack": stack_bundle,
        "ens_cfg": ens_cfg,
        "resnet": resnet,
        "res_tf": res_tf,
        "res_name": res_name,
        "unet": unet,
        "loc_thr": loc_thr,
        "loc_name": loc_name,
    }


MODELS = None


def analyze_image(input_img, custom_loc_thr: float):
    global MODELS
    if input_img is None:
        return "⚠️ Please upload an image first.", None, None, ""

    try:
        if isinstance(input_img, np.ndarray):
            pil_rgb = Image.fromarray(input_img).convert("RGB")
        else:
            pil_rgb = ImageOps.exif_transpose(input_img).convert("RGB")
    except Exception as exc:
        return f"⚠️ Unsupported or corrupted image file: {exc}", None, None, ""

    orig_w, orig_h = pil_rgb.size
    if min(orig_w, orig_h) < 16:
        return f"⚠️ Image is too small ({orig_w}×{orig_h}). Minimum size is 16×16.", None, None, ""

    if MODELS is None:
        MODELS = load_all_models()

    rgb_np = np.array(pil_rgb, dtype=np.uint8)

    # 1. Classification (06 + 07c + 08 Ensemble)
    x_lbp = extract_color_lbp(rgb_np, size=256)[None, :]
    x_hog = extract_clean_hog(rgb_np, size=128)[None, :]
    x_comb = np.hstack([x_lbp, x_hog])

    p_lbp = float(MODELS["lbp"]["calibrated"].predict_proba(x_lbp)[0, 1])
    p_hog = float(MODELS["hog"]["calibrated"].predict_proba(x_hog)[0, 1])
    p_rf = float(MODELS["rf"]["model"].predict_proba(x_comb)[0, 1])
    p_trad_stack = float(MODELS["stack"]["meta_model"].predict_proba(np.array([[p_lbp, p_hog, p_rf]]))[0, 1])

    res_img = Image.fromarray(preprocess_rgb_reflect(rgb_np, target_size=224), mode="RGB")
    res_tensor = MODELS["res_tf"](res_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p_resnet = float(torch.softmax(MODELS["resnet"](res_tensor), dim=1)[0, 1].item())

    alpha = float(MODELS["ens_cfg"].get("fixed_resnet_alpha", 0.50) or 0.50)
    p_ensemble = alpha * p_resnet + (1.0 - alpha) * p_trad_stack

    is_tampered = p_ensemble >= 0.50
    verdict = "TAMPERED (Falsifiée)" if is_tampered else "AUTHENTIC (Authentique)"
    conf = p_ensemble if is_tampered else (1.0 - p_ensemble)

    # 2. Localization (05 + 09b MobileNetV2-UNet), un-padded cleanly back to (orig_w, orig_h)
    pad_pil, (nw, nh, px, py) = resize_and_pad_pil(pil_rgb, (256, 256))
    arr_256 = (np.array(pad_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    loc_tensor = torch.from_numpy((arr_256 - mean) / std).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prob_256 = torch.sigmoid(MODELS["unet"](loc_tensor))[0, 0].cpu().numpy()

    # Remove padding and resize probability map back to original image dimensions
    prob_crop = prob_256[py:py + nh, px:px + nw]
    prob_orig = cv2.resize(prob_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    thr = float(custom_loc_thr)
    mask_bin = (prob_orig >= thr).astype(np.uint8) * 255
    tampered_pct = float(np.mean(mask_bin == 255) * 100.0)

    # Build clean red overlay on original RGB image
    overlay = rgb_np.copy()
    fg = mask_bin == 255
    if is_tampered and np.any(fg):
        overlay[fg] = (0.45 * rgb_np[fg] + 0.55 * np.array([255, 45, 45])).astype(np.uint8)
    elif not is_tampered and np.any(fg):
        # Amber exploratory highlight if Authentic so user clearly distinguishes exploratory heatmap
        overlay[fg] = (0.65 * rgb_np[fg] + 0.35 * np.array([251, 191, 36])).astype(np.uint8)

    status_md = (
        f"## Prediction: **{verdict}**\n"
        f"- **Confidence:** `{conf * 100:.1f}%` (`P(Tampered) = {p_ensemble:.4f}` using Fixed 50/50 Ensemble)\n"
        f"- **Detected Tampered Area (`thr={thr:.2f}`):** `{tampered_pct:.2f}%` of image (`{orig_w}×{orig_h}`)\n\n"
        f"| Model Component | `P(Tampered)` |\n"
        f"|---|---:|\n"
        f"| Color LBP + LinearSVC (calibrated) | `{p_lbp:.4f}` |\n"
        f"| Traditional Stacking (`08` Train-OOF) | `{p_trad_stack:.4f}` |\n"
        f"| {MODELS['res_name']} | `{p_resnet:.4f}` |\n"
        f"| **Ensemble 50/50 (`07c` + `TradStack`)** | **`{p_ensemble:.4f}`** |\n"
    )

    limitation_note = (
        "ℹ️ **Authentic prediction:** No manipulation detected by the classifier. The mask/amber overlay is exploratory only (U-Net is trained solely on Tampered pairs)."
        if not is_tampered
        else "⚠️ **Forensic Limitations:** Trained on CASIA 2.0 (median region `3.13%`). Heavy JPEG recompression (e.g., social media / WhatsApp) weakens `Color LBP` features (`06b`), and very small edits (`<1%`) remain challenging for `MobileNetV2-UNet`."
    )

    return status_md, Image.fromarray(mask_bin, mode="L"), Image.fromarray(overlay, mode="RGB"), limitation_note


def build_demo():
    try:
        global MODELS
        MODELS = load_all_models()
        default_thr = MODELS["loc_thr"]
        header_info = f"Loaded `{MODELS['res_name']}` + `08 Ensemble` + `{MODELS['loc_name']}` on `{DEVICE}`."
    except Exception as exc:
        default_thr = 0.45
        header_info = f"⚠️ Startup check: {exc}"

    with gr.Blocks(title="CASIA 2.0 Image Forgery Detection & Localization") as demo:
        gr.Markdown(
            f"# Image Forgery Detection & Localization (CASIA 2.0)\n"
            f"Upload any image (`JPG`, `PNG`, `TIF`, `BMP`) to classify **Authentic vs Tampered** and visualize the **suspected manipulated region**.\n\n"
            f"*{header_info}*"
        )
        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(type="pil", label="Upload Image")
                thr_slider = gr.Slider(0.20, 0.80, value=default_thr, step=0.05, label="Localization Mask Threshold (Val default = 0.45)")
                run_btn = gr.Button("Analyze Image", variant="primary")
            with gr.Column(scale=2):
                out_md = gr.Markdown(label="Classification Result")
                with gr.Row():
                    out_mask = gr.Image(label="Predicted Binary Mask")
                    out_overlay = gr.Image(label="Tampered Region Overlay")
                out_note = gr.Markdown()

        run_btn.click(analyze_image, inputs=[in_img, thr_slider], outputs=[out_md, out_mask, out_overlay, out_note])
    return demo


if __name__ == "__main__":
    demo = build_demo()
    share_flag = os.environ.get("GRADIO_SHARE", "0") == "1"
    launch_kwargs = {"share": share_flag}
    if "ssr_mode" in inspect.signature(demo.launch).parameters:
        launch_kwargs["ssr_mode"] = False
    demo.launch(**launch_kwargs)
