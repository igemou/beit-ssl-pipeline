import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import MiniBatchKMeans
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import timm 

def get_mae_feature_extractor(device, custom_encoder_path=None):
    """
    Loads an MAE model. If a path to custom weights is provided, it loads a 
    custom-trained encoder. Otherwise, it loads a standard pretrained MAE.
    """
    if custom_encoder_path:
        print(f"[INFO] Loading CUSTOM-TRAINED MAE encoder from: {custom_encoder_path}")
        model = timm.create_model('vit_small_patch16_224', pretrained=False)
        state_dict = torch.load(custom_encoder_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print("[INFO] Successfully loaded custom weights.")
    else:
        print("[INFO] Loading PRE-TRAINED MAE model (vit_base_patch16_224.mae) from timm...")
        model = timm.create_model('vit_base_patch16_224.mae', pretrained=True)
    
    if torch.cuda.device_count() > 1:
        print(f"[INFO] Using {torch.cuda.device_count()} GPUs for feature extraction.")
        model = nn.DataParallel(model)
        
    model = model.to(device)
    model.eval()
    return model

def extract_features(images: torch.Tensor, feature_extractor: nn.Module) -> np.ndarray:
    """Extracts feature vectors from a batch of images using the MAE encoder."""
    device = next(feature_extractor.parameters()).device
    images = images.to(device)

    with torch.no_grad():
        model_to_run = feature_extractor.module if isinstance(feature_extractor, nn.DataParallel) else feature_extractor
        patch_features = model_to_run.forward_features(images)
        patch_features = patch_features[:, 1:, :] # Discard CLS token
        patch_features = patch_features.reshape(-1, patch_features.shape[-1])

    return patch_features.cpu().numpy()

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    feature_extractor = get_mae_feature_extractor(device, args.custom_encoder_path)
    
    tfm = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(args.data_dir, transform=tfm)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    all_features_list = []
    print("[INFO] Extracting features from all image patches...")
    for imgs, _ in tqdm(dl):
        features = extract_features(imgs, feature_extractor)
        all_features_list.append(features)
    
    all_features = np.concatenate(all_features_list, axis=0)

    print(f"[INFO] Running k-means on {all_features.shape[0]} feature vectors...")
    kmeans = MiniBatchKMeans(
        n_clusters=args.num_clusters,
        batch_size=4096,
        verbose=1,
        n_init=10,
        max_iter=300
    )
    kmeans.fit(all_features)

    np.save(args.out_file, kmeans.cluster_centers_)
    print(f"Saved MAE-based codebook to {args.out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit a k-means tokenizer using a pretrained or custom MAE.")
    parser.add_argument("--custom_encoder_path", type=str, default=None, help="Path to your custom-trained MAE encoder weights (.ckpt).")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the training data directory.")
    parser.add_argument("--out_file", type=str, default="codebook_mae.npy", help="Output file for the new codebook.")
    parser.add_argument("--num_clusters", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()
    main(args)