import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as t
from PIL import Image
from collections import OrderedDict
import numpy as np
import os

# ── Page Config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Breast Cancer Detector",
    page_icon="🔬",
    layout="centered",
)

# ── Custom CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Let Streamlit handle the background theme automatically */
    .title {
        font-size: 2.6rem;
        font-weight: 800;
        text-align: center;
        /* Modern gradient text that works on both light and dark modes */
        background: -webkit-linear-gradient(45deg, #e056fd, #ff7979);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0rem;
        padding-bottom: 0rem;
    }
    .subtitle {
        text-align: center;
        font-size: 1.05rem;
        font-weight: 400;
        opacity: 0.75; /* Adapts to theme text color gracefully */
        margin-bottom: 2rem;
    }
    .result-box {
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        text-align: center;
        font-size: 1.8rem;
        font-weight: 800;
        letter-spacing: 1px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    /* Use rgba backgrounds so they blend with dark/light themes */
    .malignant {
        background-color: rgba(231, 76, 60, 0.1);
        border: 2px solid #e74c3c;
        color: #e74c3c;
    }
    .benign {
        background-color: rgba(39, 174, 96, 0.1);
        border: 2px solid #27ae60;
        color: #27ae60;
    }
    div[data-testid="stImage"] img {
        border-radius: 12px;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
        border: 1px solid rgba(255,255,255,0.05);
    }
    /* Subtle emphasis on metric values */
    div[data-testid="stMetricValue"] {
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Model Definition ─────────────────────────────────────────────────────

def conv3x3(in_channels, out_channels, stride=1, padding=1, bias=True, groups=1):    
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=bias, groups=groups)

def conv5x5(in_channels, out_channels, stride=1, padding=1, bias=True, groups=1):    
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=bias, groups=groups)

def conv1x1(in_channels, out_channels, groups=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, groups=groups, stride=1)

def channel_shuffle(x, groups):
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups
    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, height, width)
    return x

class Shuffle3x3(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3, grouped_conv=True):
        super(Shuffle3x3, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.grouped_conv = grouped_conv
        self.groups = groups
        self.bottleneck_channels = self.out_channels // 4
        self.first_1x1_groups = self.groups if grouped_conv else 1
        self.g_conv_1x1_compress = self._make_grouped_conv1x1(
            self.in_channels, self.bottleneck_channels, self.first_1x1_groups, batch_norm=True, relu=True)
        self.depthwise_conv3x3 = conv3x3(self.bottleneck_channels, self.bottleneck_channels, groups=self.bottleneck_channels)
        self.bn_after_depthwise = nn.BatchNorm2d(self.bottleneck_channels)
        self.g_conv_1x1_expand = self._make_grouped_conv1x1(
            self.bottleneck_channels, self.out_channels, self.groups, batch_norm=True, relu=False)

    def _make_grouped_conv1x1(self, in_channels, out_channels, groups, batch_norm=True, relu=False):
        modules = OrderedDict()
        conv = conv1x1(in_channels, out_channels, groups=groups)
        modules['conv1x1'] = conv
        if batch_norm:
            modules['batch_norm'] = nn.BatchNorm2d(out_channels)
        if relu:
            modules['relu'] = nn.ReLU()
        if len(modules) > 1:
            return nn.Sequential(modules)
        else:
            return conv

    def forward(self, x):
        residual = x
        out = self.g_conv_1x1_compress(x)
        out = channel_shuffle(out, self.groups)
        out = self.depthwise_conv3x3(out)
        out = self.bn_after_depthwise(out)
        out = self.g_conv_1x1_expand(out)
        out = out + residual
        return F.relu(out)

class Shuffle5x5(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3, grouped_conv=True):
        super(Shuffle5x5, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.grouped_conv = grouped_conv
        self.groups = groups
        self.bottleneck_channels = self.out_channels // 4
        self.first_1x1_groups = self.groups if grouped_conv else 1
        self.g_conv_1x1_compress = self._make_grouped_conv1x1(
            self.in_channels, self.bottleneck_channels, self.first_1x1_groups, batch_norm=True, relu=True)
        self.depthwise_conv5x5 = conv5x5(self.bottleneck_channels, self.bottleneck_channels, groups=self.bottleneck_channels)
        self.bn_after_depthwise = nn.BatchNorm2d(self.bottleneck_channels)
        self.g_conv_1x1_expand = self._make_grouped_conv1x1(
            self.bottleneck_channels, self.out_channels, self.groups, batch_norm=True, relu=False)

    def _make_grouped_conv1x1(self, in_channels, out_channels, groups, batch_norm=True, relu=False):
        modules = OrderedDict()
        conv = conv1x1(in_channels, out_channels, groups=groups)
        modules['conv1x1'] = conv
        if batch_norm:
            modules['batch_norm'] = nn.BatchNorm2d(out_channels)
        if relu:
            modules['relu'] = nn.ReLU()
        if len(modules) > 1:
            return nn.Sequential(modules)
        else:
            return conv

    def forward(self, x):
        residual = x
        out = self.g_conv_1x1_compress(x)
        out = channel_shuffle(out, self.groups)
        out = self.depthwise_conv5x5(out)
        out = self.bn_after_depthwise(out)
        out = self.g_conv_1x1_expand(out)
        out = out + residual
        return F.relu(out)

class DRB(nn.Module):
    def __init__(self, n_features):
        super(DRB, self).__init__()
        self.features = n_features
        self.groups = 4
        self.shuffle3x3 = Shuffle3x3(in_channels=self.features, out_channels=self.features, groups=self.groups)
        self.shuffle5x5 = Shuffle5x5(in_channels=self.features, out_channels=self.features, groups=self.groups)
        self.outConv = nn.Conv2d(2*self.features, self.features, kernel_size=3, stride=1, padding=1)
        self.relu6 = nn.ReLU6()

    def forward(self, x):
        x_shuff3x3 = self.shuffle3x3(x)
        x_shuff5x5 = self.shuffle5x5(x)
        out = torch.cat((x_shuff3x3, x_shuff5x5), 1)
        out = self.outConv(out)
        return self.relu6(out)

class CALayer(nn.Module):
    def __init__(self, channels, reduction=16):
        super(CALayer, self).__init__()
        self.GlobalAvgPool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv_du = nn.Sequential(
            nn.Conv2d(channels, channels//reduction, 1, padding=0, bias=True),
            nn.ReLU(),
            nn.Conv2d(channels//reduction, channels, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.GlobalAvgPool(x)
        y = self.conv_du(y)
        return x * y

class RDAB(nn.Module):
    def __init__(self, n_blocks, n_features, reductions=16):
        super(RDAB, self).__init__()
        self.msb = DRB(n_features)
        self.ca = CALayer(n_features, reductions)
        m = []
        for i in range(n_blocks):
            m.append(DRB(n_features))
            if (i == n_blocks - 1):
                m.append(nn.Sigmoid())
        self.body = nn.Sequential(*m)
        self.relu = nn.ReLU()

    def forward(self, x):
        x_msb = self.body(x)
        x_ca = self.ca(x)
        out = x_ca + x_msb
        return self.relu(out)

class DRDANet(nn.Module):
    def __init__(self, num_blocks=4, num_classes=2, num_channels=3):
        super(DRDANet, self).__init__()
        self.conv_in = nn.Sequential(
            nn.Conv2d(num_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.maxpool = nn.MaxPool2d((2, 2))
        self.dsrcab_1 = RDAB(n_blocks=num_blocks, n_features=32, reductions=16 // 2)
        self.dsrcab_2 = RDAB(n_blocks=num_blocks, n_features=64, reductions=16)
        self.conv2 = nn.Sequential(
            nn.Conv2d(160, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.dsrcab_3 = RDAB(n_blocks=num_blocks, n_features=128, reductions=16)
        self.conv3 = nn.Sequential(
            nn.Conv2d(352, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.dsrcab_4 = RDAB(n_blocks=num_blocks, n_features=256, reductions=32)
        self.conv4 = nn.Sequential(
            nn.Conv2d(736, 512, 3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        self.conv_f = nn.Sequential(
            nn.Conv2d(512, 256, 2, stride=2, padding=0),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.fc1 = nn.Linear(256 * 7 * 7, 2048)
        self.fc2 = nn.Linear(512, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.clf = nn.Sigmoid()

    def forward(self, x):
        x = self.conv_in(x)
        x1 = self.maxpool(x)
        x2 = self.dsrcab_1(x1)
        x2 = torch.cat((x1, x2), 1)
        x2 = self.maxpool(x2)
        x3 = self.dsrcab_2(x2)
        x3 = torch.cat((x3, x2), 1)
        x1_1 = self.maxpool(x1)
        x3 = torch.cat((x3, x1_1), 1)
        x3 = self.conv2(x3)
        x3 = self.maxpool(x3)
        x4 = self.dsrcab_3(x3)
        x4 = torch.cat((x4, x3), 1)
        x2_1 = self.maxpool(x2)
        x4 = torch.cat((x4, x2_1), 1)
        x1_2 = self.maxpool(x1_1)
        x4 = torch.cat((x4, x1_2), 1)
        x4 = self.conv3(x4)
        x4 = self.maxpool(x4)
        x5 = self.dsrcab_4(x4)
        x5 = torch.cat((x5, x4), 1)
        x3_1 = self.maxpool(x3)
        x5 = torch.cat((x5, x3_1), 1)
        x2_2 = self.maxpool(x2_1)
        x5 = torch.cat((x5, x2_2), 1)
        x1_3 = self.maxpool(x1_2)
        x5 = torch.cat((x5, x1_3), 1)
        x5 = self.conv4(x5)
        out = self.maxpool(x5)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc2(out)
        out = self.clf(out)
        return out


# ── Inference Helpers ────────────────────────────────────────────────────

NORMALIZE = t.Normalize(mean=[0.485, 0.456, 0.406], std=[0.529, 0.524, 0.525])
TRANSFORM  = t.Compose([t.Resize((224, 224)), t.ToTensor(), NORMALIZE])

@st.cache_resource(show_spinner="Loading model…")
def load_model(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(ckpt_path, map_location=device)
    
    # Handle both full checkpoints (dicts) and raw state_dicts
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        num_blocks = ckpt.get("num_blocks", 7)
        num_classes = ckpt.get("num_classes", 2)
    else:
        state_dict = ckpt
        num_blocks = 7
        num_classes = 2
        
    # Handle 'module.' prefix if the model was saved using DataParallel
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    model  = DRDANet(num_blocks=num_blocks, num_classes=num_classes)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, device, ckpt

def predict(model, device, pil_img: Image.Image):
    tensor = TRANSFORM(pil_img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    pred = int(np.argmax(probs))
    return pred, probs   # 0 = Benign, 1 = Malignant


# ── UI ───────────────────────────────────────────────────────────────────

MODEL_PATH = "drdanet7_200x_final.pth"

st.markdown('<p class="title">🔬 Breast-cancer Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">DRDANet Architecture · BreaKHis Dataset · 200× Magnification</p>',
            unsafe_allow_html=True)

# Sidebar – model info (Upload removed)
with st.sidebar:
    st.header("⚙️ Model")
    st.markdown("**Model:** DRDANet-7  \n**Classes:** Benign · Malignant  \n**Input:** 224 × 224 RGB")
    st.markdown(f"**Loaded Weights:** `{MODEL_PATH}`")

# Main – image upload
uploaded_img = st.file_uploader(
    "Choose a histology slide image for prediction",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
)

if uploaded_img:
    pil_img = Image.open(uploaded_img).convert("RGB")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(pil_img, use_container_width=True)

    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model file `{MODEL_PATH}` not found in the same directory as the script. Please ensure the file is present.")
    else:
        try:
            model, device, ckpt = load_model(MODEL_PATH)

            with st.spinner("Running inference…"):
                pred, probs = predict(model, device, pil_img)

            label     = "Malignant" if pred == 1 else "Benign"
            css_class = "malignant" if pred == 1 else "benign"
            icon      = "⚠️" if pred == 1 else "✅"
            conf_mal  = float(probs[1]) * 100
            conf_ben  = float(probs[0]) * 100

            st.markdown(
                f'<div class="result-box {css_class}">{icon} {label}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("#### Prediction probabilities")
            col_a, col_b = st.columns(2)
            col_a.metric("Benign",    f"{conf_ben:.1f}%")
            col_b.metric("Malignant", f"{conf_mal:.1f}%")
            st.progress(int(conf_mal), text=f"Malignant confidence: {conf_mal:.1f}%")

            if isinstance(ckpt, dict):
                val_acc = ckpt.get("val_acc", None)
                if val_acc:
                    st.caption(f"Checkpoint: epoch {ckpt.get('epoch', '–')} · best val acc {val_acc:.2f}%")

        except Exception as e:
            st.error(f"Model error: {e}")

else:
    st.info("\n Supported formats: PNG, JPG, JPEG, TIF, TIFF.")

# st.markdown("---")
# st.warning("**Note:** This tool is for research and educational purposes only. It is *not* a substitute for professional medical diagnosis.")