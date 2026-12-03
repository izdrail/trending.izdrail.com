"""Entry point. Application code lives in the app/ package; `uvicorn main:app` keeps working."""
from app.factory import create_app

app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=1099, reload=True)
