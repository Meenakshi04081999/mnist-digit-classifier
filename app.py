from fastapi import FastAPI
import torch
from model import MnistModel
from fastapi import UploadFile, File
from PIL import Image
from torchvision.transforms import ToTensor

app = FastAPI()

model = MnistModel()
model.load_state_dict(
    torch.load("mnist_model.pth", map_location="cpu")
)

model.eval()

@app.get("/")
def home():
    return {"message":"MNIST API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file)
    image = image.convert("L")
    image = image.resize((28,28))
    
    transform = ToTensor()
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        
    prediction = outputs.argmax(dim = 1).item()
    
    return {
        "digit" : prediction
    }
