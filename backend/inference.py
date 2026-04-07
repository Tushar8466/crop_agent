import torch
# from dataset import CropDataset
from models import get_model
from env import CropEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# dataset = CropDataset("dataset/")
model = get_model(len(dataset.classes)).to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

env = CropEnv(dataset)

total_reward = 0
episodes = 100

for _ in range(episodes):
    state = env.reset()

    with torch.no_grad():
        state = state.unsqueeze(0).to(device)
        output = model(state)

        probs = torch.softmax(output, dim=1)
        action = torch.argmax(probs).item()
        confidence = torch.max(probs).item()

    _, reward, _, _ = env.step(action, confidence)
    total_reward += reward

print("🎯 Average Reward:", total_reward / episodes)