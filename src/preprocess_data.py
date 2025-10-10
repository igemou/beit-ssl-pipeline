import argparse
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import timm
from train_dvae import dVAE

def get_feature_extractor(tokenizer_type: str, device, tokenizer_ckpt: str = None):
    """Loads the appropriate feature extractor for DINO, MAE, or dVAE."""
    print(f"[INFO] Loading {tokenizer_type.upper()} feature extractor...")

    if tokenizer_type == 'dino':
        model = timm.create_model('vit_small_patch16_224.dino', pretrained=True)
        embed_dim = 384
    elif tokenizer_type == 'mae_pretrained':
        model = timm.create_model('vit_base_patch16_224.mae', pretrained=True)
        embed_dim = 768
    elif tokenizer_type == 'mae_custom':
        if tokenizer_ckpt is None:
            raise ValueError("Specify --tokenizer_ckpt for mae_custom.")
        model = timm.create_model('vit_small_patch16_224', pretrained=False)
        checkpoint = torch.load(tokenizer_ckpt, map_location='cpu')
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=False)
        embed_dim = 384
    elif tokenizer_type == 'dvae':
        if tokenizer_ckpt is None:
            raise ValueError("Specify --tokenizer_ckpt for the dVAE.")
        dvae_model = dVAE.load_from_checkpoint(tokenizer_ckpt)
        model = dvae_model._encoder
        embed_dim = dvae_model.hparams.embedding_dim
    else:
        raise ValueError(f"Unknown tokenizer_type: {tokenizer_type}")

    if torch.cuda.device_count() > 1:
        print(f"[INFO] Using {torch.cuda.device_count()} GPUs.")
        model = nn.DataParallel(model)
    
    model = model.to(device)
    model.eval()
    return model, embed_dim

class ImageFolderWithPaths(datasets.ImageFolder):
    """Custom dataset that includes image paths with each sample for saving."""
    def __getitem__(self, index):
        original_tuple = super().__getitem__(index)
        path = self.imgs[index][0]
        return original_tuple + (path,)

def main(args):
    print(f"--- Starting Memory-Safe Pre-processing for '{args.tokenizer_type.upper()}' ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    feature_extractor, embed_dim = get_feature_extractor(args.tokenizer_type, device, args.tokenizer_ckpt)
    codebook = np.load(args.codebook_path)

    if codebook.shape[1] != embed_dim:
        raise ValueError(f"Codebook dim ({codebook.shape[1]}) != feature dim ({embed_dim}).")

    codebook_tensor = torch.from_numpy(codebook).float().to(device)

    # Use a simple, non-augmenting transform for creating canonical tokens
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = ImageFolderWithPaths("data/galaxy10/train", transform=transform)
    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Processing {len(dataset)} images and saving to '{args.save_dir}'...")

    for image_batch, _, paths in tqdm(data_loader, desc="Processing batches"):
        image_batch = image_batch.to(device)
        with torch.no_grad():
            model_to_run = feature_extractor.module if isinstance(feature_extractor, nn.DataParallel) else feature_extractor

            num_patches = -1 # Placeholder

            if args.tokenizer_type in ['dino', 'mae_pretrained', 'mae_custom']:
                patch_features = model_to_run.forward_features(image_batch)
                patch_features = patch_features[:, 1:, :]
                patch_features_flat = patch_features.reshape(-1, embed_dim)
                num_patches = patch_features.shape[1] # This will be 196
            
            elif args.tokenizer_type == 'dvae':
                feature_map = model_to_run(image_batch)
                B, D, H, W = feature_map.shape
                patch_features_flat = feature_map.permute(0, 2, 3, 1).reshape(B * H * W, D)
                num_patches = H * W # This will be 56*56 = 3136

            dist = torch.cdist(patch_features_flat, codebook_tensor)
            patch_ids_flat = torch.argmin(dist, dim=1)

            # Use the dynamically calculated num_patches
            patch_ids_batch = patch_ids_flat.reshape(image_batch.size(0), num_patches).cpu().numpy()

            for i, patch_ids in enumerate(patch_ids_batch):
                base_filename = os.path.splitext(os.path.basename(paths[i]))[0]
                save_path = os.path.join(args.save_dir, f"{base_filename}.npy")
                np.save(save_path, patch_ids.astype(np.int64))
                
    print(f"Pre-processing complete. Files saved to '{args.save_dir}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-compute visual tokens for a dataset.")
    parser.add_argument("--tokenizer_type", type=str, required=True,
                        choices=['dino', 'mae_pretrained', 'mae_custom', 'dvae'])
    parser.add_argument("--tokenizer_ckpt", type=str, default=None,
                        help="Path to custom MAE or dVAE checkpoint.")
    parser.add_argument("--codebook_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()
    main(args)