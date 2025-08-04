import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
from fastapi import FastAPI
from fastapi import File,UploadFile
import io
from fastapi.responses import JSONResponse

# Model Architecture

class MineAlex(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0),
            nn.MaxPool2d(kernel_size=3, stride=2),

            nn.Conv2d(96, 256, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0),
            nn.MaxPool2d(kernel_size=3, stride=2),

            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),

            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),

            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.feature(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
        ])
model = MineAlex(num_classes=10)
model.load_state_dict(torch.load("best_alexnet_model.pth", map_location=torch.device("cpu")))
model.eval()


# Dictionary of outputs.
class_dict = {
    1: ['tench', 'Tinca tinca'],
    2: ['English springer', 'English springer spaniel'],
    3: ['cassette player'],
    4: ['chain saw', 'chainsaw'],
    5: ['church', 'church building'],
    6: ['French horn', 'horn'],
    7: ['garbage truck', 'dustcart'],
    8: ['gas pump', 'gasoline pump', 'petrol pump', 'island dispenser'],
    9: ['golf ball'],
    10: ['parachute', 'chute']
}

app = FastAPI()

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        # Add batch dimension
        img_tensor = transform(image).unsqueeze(0)  

        with torch.no_grad():
            output = model(img_tensor)
            pred_index = torch.argmax(output, dim=1).item() + 1  

        predicted_label = class_dict.get(pred_index, ['Unknown'])[0]  # Just returning the first label , since there are many names for the same label in the  clas dictionary.

        return JSONResponse(content={'Predicted_Class': predicted_label})

    except Exception as e:
        return JSONResponse(status_code=500, content={'error': str(e)})
