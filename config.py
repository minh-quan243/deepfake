# config.py
VIDEO_FPS_SAMPLE = 3
BATCH_SIZE = 32
DEVICE = "cuda"
MODEL_NAME = "efficientnet_b3"   # hoặc convnext_base, vit_base_patch16_224
CKPT_PATH = None                 # đặt đường dẫn checkpoint fine-tuned nếu có
IMG_SIZE = 300                   # mặc định; sẽ override bởi backbone.default_cfg
NUM_WORKERS = 4
RESULTS_DIR = "results"
