# Running the FastAPI and Gradio apps with ELECTRA-small

Both apps load every model folder they find under `models/` at startup, so ELECTRA-small has to be downloaded there first. See `docs/electra_small_model_card.md` for the model card and the Drive link for the weights.

## Setup

```sh
pip install -r requirements.txt
# models/electra_small/ must exist before starting either app
```

## FastAPI backend (`api/app.py`)

```sh
uvicorn api.app:app --reload
```

- Swagger UI: http://127.0.0.1:8000/docs
- `GET /health` returns `{"status": "ok", "models_loaded": [...]}`. `electra_small` has to appear in that list; if it does not, the folder is missing or in the wrong place.
- `GET /models` lists the available model keys.
- `POST /predict` with a JSON body:

```json
{"text": "the text you want to classify", "model": "electra_small"}
```

The response has `model`, `label` (`Human` or `AI`), `confidence`, `probabilities` for both classes, and `inference_time_ms`.

Behaviour worth knowing: models are loaded once at startup, not per request; input is tokenized with `max_length=256`; text shorter than 10 characters is rejected with 422; an unknown model key returns 400 with the list of available keys; and if `models/` is empty the endpoint returns 503.

## Gradio app (`api/app_gradio.py`)

```sh
python api/app_gradio.py
```

This opens a local Gradio page with a text box and a model dropdown; pick `electra_small` in the dropdown. It returns the Human/AI probabilities and updates live as you type. Inputs under 20 characters return `{"Human": 0.0, "AI": 0.0}` instead of a prediction.

## Front end

`frontend/index.html` sends the text to the FastAPI backend, so start `api/app.py` first and open the page in a browser.
