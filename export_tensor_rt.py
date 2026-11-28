import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLO modelini TensorRT FP16 engine formatına dönüştürür")
    parser.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt", help="PyTorch .pt ağırlık yolu")
    parser.add_argument("--imgsz", type=int, default=512, help="Giriş görüntü boyutu")
    parser.add_argument("--workspace", type=int, default=4, help="TensorRT maksimum çalışma belleği (GB)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    engine_path = model.export(
        format="engine",
        quantize="fp16",
        imgsz=args.imgsz,
        device=0,
        workspace=args.workspace,
    )
    print(f"TensorRT FP16 engine oluşturuldu: {engine_path}")


if __name__ == "__main__":
    main()