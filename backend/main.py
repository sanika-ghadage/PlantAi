from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
import uvicorn
from model_service import get_prediction, MODELS
from typing import Optional, List
import models
from database import engine, SessionLocal
from auth import get_current_user, get_db, verify_password, get_password_hash, create_access_token, ACCESS_TOKEN_EXPIRE_MINUTES
from datetime import timedelta
from pydantic import BaseModel

# Create tables
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="Plant Disease Detection API")

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserCreate(BaseModel):
    username: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class PredictionInDB(BaseModel):
    plant_type: str
    disease: str
    confidence: float
    timestamp: str

@app.post("/register", response_model=Token)
async def register(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(models.User).filter(models.User.username == user.username).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username already registered")
    
    hashed_password = get_password_hash(user.password)
    new_user = models.User(username=user.username, hashed_password=hashed_password)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": new_user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/")
async def root():
    return {"message": "Plant Disease Detection API is running"}

@app.get("/models")
async def list_models():
    return {"models": list(MODELS.keys()) + ["Ensemble"]}

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("Ensemble"),
    token: Optional[str] = Form(None), # Optional token for history
    db: Session = Depends(get_db)
):
    # Read file
    contents = await file.read()
    
    # Get Prediction (NO CHANGES TO MODEL LOGIC)
    result = get_prediction(contents, model_name, filename=file.filename)
    
    # If user is logged in, save to history
    if token and token != "undefined" and token != "null":
        try:
            # Manually verify token to avoid 401 on bad token (just skip saving)
            from auth import SECRET_KEY, ALGORITHM, jwt
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            username = payload.get("sub")
            user = db.query(models.User).filter(models.User.username == username).first()
            
            if user:
                history_entry = models.PredictionHistory(
                    user_id=user.id,
                    image_filename=file.filename,
                    plant_type=result["plant"],
                    disease=result["disease"],
                    confidence=result["accuracy"]
                )
                db.add(history_entry)
                db.commit()
                print(f"✅ Saved history for user: {username}")
        except Exception as e:
            print(f"⚠️ Could not save history: {e}")

    return result

@app.get("/history")
async def read_history(current_user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    history = db.query(models.PredictionHistory).filter(models.PredictionHistory.user_id == current_user.id).all()
    return history

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
