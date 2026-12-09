# PROST – AI Story Scene Generator

Describe a scene in a chat, and PROST turns it into a cartoon-style picture with a caption. Add scene after scene to build a story, then download it as a comic-book PDF.

## How it works

| Step | Model |
|---|---|
| Detect the emotion of your prompt | `j-hartmann/emotion-english-distilroberta-base` |
| Generate the image (emotion-aware cartoon style) | Stable Diffusion 1.5 |
| Write a caption | `nlpconnect/vit-gpt2-image-captioning` |
| Check the new scene fits the previous one | `facebook/bart-large-mnli` (zero-shot) |

- **Backend:** FastAPI (Python), in `backend/`
- **Frontend:** React + Tailwind CSS chat UI, in `chatbot-frontend/`, with PDF export via jsPDF

Runs on a 4 GB GPU: Stable Diffusion uses CPU offloading and attention slicing, and the smaller models run on the CPU.

## Run it locally

**Requirements:** Python 3.10+, Node.js 18+, an NVIDIA GPU with 4 GB+ VRAM (CPU works, but slowly).

### Backend
```bash
cd backend
pip install -r requirements.txt
# Windows + NVIDIA GPU: make sure you have the CUDA build of PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
cp .env.example .env        # Windows: copy .env.example .env
python main.py
```
The API runs on http://localhost:8000. Check http://localhost:8000/health to confirm all models are loaded. The first start downloads about 3 GB of models.

### Frontend
```bash
cd chatbot-frontend
npm install
npm start
```
Open http://localhost:3000 and describe your first scene.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/generate-scene` | Generate an image and caption from a prompt |
| POST | `/check-coherence` | Check that a new prompt continues the previous scene |
| GET | `/health` | Model and memory status |
| GET | `/system-info` | GPU / PyTorch details |

## Troubleshooting

- **CUDA out of memory:** set `SD_IMAGE_SIZE=448` in `backend/.env` and close other programs that use the GPU.
- **Errors in the chat:** the message shows the reason, and `backend/app.log` has the full details.
