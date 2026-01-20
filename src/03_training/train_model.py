# 세그멘테이션 모델을 학습하고 체크포인트를 저장한다.
import torch
from model import UNet   # 네가 쓴 모델 클래스명으로 수정

# ===== 설정 =====
ckpt_path = "checkpoints/unet_soma_best.pth"
device = "cpu"   # 저장만 할 거라 cpu로 충분

# ===== 모델 로드 =====
model = UNet(
    in_channels=1,      # 네 설정에 맞게
    out_channels=1
)

ckpt = torch.load(ckpt_path, map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# ===== "정식" 저장 (재사용용) =====
save_path = "checkpoints/unet_soma_infer.pth"
torch.save({
    "model_state_dict": model.state_dict()
}, save_path)

print(f"✅ Model saved for inference: {save_path}")
