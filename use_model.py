import numpy as np, torch
from nowcast_practical import Nowcaster, to_net, from_net

models = []
for seed in [0, 1, 2]:
    m = Nowcaster()
    m.load_state_dict(torch.load(f"convlstm_seed{seed}.pt", map_location="cpu"))
    m.eval()
    models.append(m)

# Replace this with 6 real radar frames (mm/h, 64 x 64, 5 minutes apart)
past = np.zeros((6, 64, 64), dtype=np.float32)

x = torch.from_numpy(to_net(past).astype(np.float32))[None]
with torch.no_grad():
    forecast = np.mean([from_net(m(x)[0].numpy()) for m in models], axis=0)
print("Models loaded. Forecast shape:", forecast.shape)
