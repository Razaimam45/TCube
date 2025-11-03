import torch
from clip import load, tokenize
import torchvision.transforms as transforms
import torch.optim as optim
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm
import os
import medmnist
from medmnist import INFO

def build_medmnist_dataset(data_root, set_id, transform, split='test', size=224, download=False):
    """Loads the MedMNIST dataset."""
    info = INFO[set_id]
    task = info['task']
    DataClass = getattr(medmnist, info['python_class'])
    dataset = DataClass(split=split, transform=transform, size=size, download=download, root=data_root)
    return dataset, task

def prepare_data(data_root, set_id, modality, batch_size=128, train_split='train', test_split='test'):
    """Prepares the dataset and text prompts for CLIP."""
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.Lambda(lambda image: image.convert('RGB')),
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])
    ])
    train_dataset, task = build_medmnist_dataset(data_root, set_id, transform, split=train_split, size=224, download=False)
    test_dataset, _ = build_medmnist_dataset(data_root, set_id, transform, split=test_split, size=224, download=False)
    train_loader = data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    classnames = list(INFO[set_id]['label'].values())
    with torch.no_grad():
        texts = [f"A photo of a {classnames[i]} {modality}" for i in range(len(classnames))]
        text_tokens = tokenize(texts).to(device)
        text_features = model.encode_text(text_tokens)
    return train_loader, test_loader, text_features

def train_clip(model, text_features, dataloader, save_dir, set_id, epochs=50):
    """Trains the CLIP model."""
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-5, eps=1e-8, amsgrad=True)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)
    loss_fn = nn.CrossEntropyLoss()
    os.makedirs(save_dir, exist_ok=True)
    for epoch in tqdm(range(epochs)):
        total_loss = 0.0
        for images, labels in (dataloader):
            images, labels = images.to(device), labels.squeeze(-1).to(device)
            optimizer.zero_grad()
            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=1, keepdim=True)
            text_features = text_features / text_features.norm(dim=1, keepdim=True)
            logits_per_image = image_features @ text_features.T
            logits_per_text = logits_per_image.T
            loss = (loss_fn(logits_per_image, labels) + loss_fn(logits_per_text.T, labels)) / 2
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step(total_loss)
        # print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")
        tqdm.write(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")
    model_path = os.path.join(save_dir, f"fine_tuned_clip_{set_id}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved at {model_path}")
    return model_path

def evaluate_clip(model, dataloader, text_features):
    """Evaluates the CLIP model."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images, labels = images.to(device), labels.squeeze(-1).to(device)
            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=1, keepdim=True)
            text_features = text_features / text_features.norm(dim=1, keepdim=True)
            logits_per_image = image_features @ text_features.T
            predictions = logits_per_image.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    accuracy = correct / total * 100
    print(f"Evaluation Accuracy: {accuracy:.2f}%")
    return accuracy

if __name__ == "__main__":
    arch = 'RN50'
    device = 'cuda:6'
    DOWNLOAD_ROOT = '~/.cache/clip'
    model, _, _ = load(arch, device=device, download_root=DOWNLOAD_ROOT, jit=False)
    data_root = "/home/raza.imam/Documents/Umaima/TPT/MedMNIST"
    save_dir = "/home/raza.imam/Documents/Umaima/TPT/finetuned_models/"
    datasets = {
        # 'pathmnist': ['colon pathology', 'val'], #DONE on val
        # 'octmnist': ['retinal OCT', 'val'], #DONE on val
        # 'pneumoniamnist': ['chest x-ray', 'train'], #DONE on train
        'retinamnist': ['fundus camera', 'train'], #DONE on train
        # 'breastmnist': ['breast ultrasound', 'train'], #DONE on train
        # 'dermamnist': ['dermatoscopy of skin lesion', 'train'], #DONE on train
        # 'bloodmnist': ['blood cell microscopic image', 'train'], #DONE on train
        # 'organamnist': ['axial view of abdominal CT scan', 'val'],
        # 'organcmnist': ['coronal view of abdominal CT scan', 'train'],
        # 'organsmnist': ['sagittal view of abdominal CT scan', 'train'],
    }
    epochs = 25 #Constant across all datasets
    batch_size = 32 #Constant across all datasets
    
    for set_id, modality in datasets.items():
        print(f"Training on dataset: {set_id} with modality: {modality[0]}")
        train_loader, test_loader, text_features = prepare_data(data_root, set_id, modality[0], batch_size, train_split=modality[1])
        evaluate_clip(model, test_loader, text_features)
        model_path = train_clip(model, text_features, train_loader, os.path.join(save_dir, arch.replace('/', '_')), set_id, epochs=epochs)
        model.load_state_dict(torch.load(model_path))
        model.to(device)
        evaluate_clip(model, test_loader, text_features)
        print(f"Fine-tuning completed and model evaluation done for {set_id}!")
        del train_loader, test_loader, text_features
