# HORJE AI Background Remover

Separate experimental API for HORJE. It does not modify or replace the existing `https://removebg.horje.com/bg-ai2/` service.

## Included
- FastAPI `POST /v1/remove`
- `u2net_human_seg` for human/family photos
- `isnet-general-use` for general objects
- `u2net` for comparison
- Transparent PNG output, upload limits, optional API-key protection
- GitHub Actions CI, Dockerfile

**Hosting note:** GitHub Actions builds and tests this project; it is not a permanent inference server. A separate host is required for a continuously available public API. Free GPU hosting is quota-limited and may sleep/stop.

## Local setup (Python 3.10)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Health: `http://localhost:8000/health`

## API example
```bash
curl -X POST http://localhost:8000/v1/remove \
  -F "image=@family.jpg" \
  -F "model=u2net_human_seg" \
  --output result.png
```
If `HORJE_API_KEY` is set, include `-H "X-API-Key: YOUR_KEY"`.

First model use downloads weights and can be slow. Check each model's weights/dependency license before commercial use; package support does not guarantee commercial rights.

## Production integration
Keep the current self-hosted API unchanged. Test this service separately, then integrate it as an optional endpoint with fallback to `/bg-ai2/remove` only after quality and load tests.
