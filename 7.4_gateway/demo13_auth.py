"""
demo13_auth.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to protect an AI API with JWT (JSON Web Token) authentication:
users log in once to get a token, then attach that token to every
subsequent request instead of re-sending a username/password.

WHAT IS A JWT?
------------------------------------------------------------
A JWT is a compact, signed string with 3 dot-separated parts:

    header.payload.signature

    HEADER    -> which algorithm was used to sign it (e.g. HS256)
    PAYLOAD   -> claims: user info + `exp` (expiry timestamp) etc.
                 NOTE: payload is only BASE64-ENCODED, not encrypted -
                 anyone can read it. Never put secrets in the payload!
    SIGNATURE -> HMAC(header + "." + payload, SECRET_KEY)
                 This is what makes the token TRUSTABLE: if anyone
                 tampers with the payload, the signature won't match
                 anymore when the server re-checks it, and the
                 request is rejected.

The server never has to "remember" who's logged in (no server-side
session storage) - it just re-verifies the signature on every
request using its SECRET_KEY. This is what makes JWTs "stateless"
and easy to scale across many server instances.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- POST /token -> exchange username+password for a signed JWT
- A FastAPI dependency that extracts + verifies the Bearer token
  on every protected route
- POST /ask   -> protected: requires a valid, unexpired JWT
- GET  /me    -> protected: returns the user info FROM the token
- Token expiry (30 minutes) and what happens when a token expires

HOW TO RUN
------------------------------------------------------------
    python demo13_auth.py

Then, step by step:

1) Log in to get a token:
    curl -X POST http://127.0.0.1:8007/token \
      -H "Content-Type: application/x-www-form-urlencoded" \
      -d "username=admin&password=password123"

2) Copy the "access_token" from the response, then call a
   protected endpoint with it as a Bearer token:
    curl http://127.0.0.1:8007/me \
      -H "Authorization: Bearer <paste-token-here>"

3) Try calling /me WITHOUT a token -> 401 Unauthorized.
4) Try calling /me with a WRONG/garbled token -> 401 Unauthorized.

Demo users (hardcoded, no database):
    username=admin  password=password123
    username=user   password=demo456

WHAT TO OBSERVE
------------------------------------------------------------
- /token rejects wrong passwords with 401.
- /ask and /me both reject requests with no `Authorization` header,
  or an invalid/expired one, with 401.
- Decode your token at https://jwt.io (paste it in, no key needed
  to just VIEW the payload) to see the header/payload/signature
  structure described above.
============================================================
"""

import os
from datetime import datetime, timedelta, timezone

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from openai import OpenAI
from passlib.context import CryptContext
from pydantic import BaseModel, Field

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "llama-3.3-70b-versatile"

# ------------------------------------------------------------
# JWT configuration
# ------------------------------------------------------------
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "module7-demo-secret-change-me")
ALGORITHM = "HS256"                    # HMAC-SHA256: symmetric signing, same key signs & verifies
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Tells FastAPI's auto-docs (/docs) where to send users to get a
# token, and lets us extract the "Authorization: Bearer <token>"
# header automatically via Depends(oauth2_scheme).
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

app = FastAPI(
    title="Module 7 - Demo 13: JWT Auth for AI APIs",
    description="Teaching demo: JWT-based authentication protecting Groq-backed endpoints.",
    version="1.0.0",
)

# ------------------------------------------------------------
# Hardcoded demo "user database" (no real DB needed).
# Passwords are stored HASHED (bcrypt), never in plain text -
# this is standard practice even for a throwaway demo, so
# students see the RIGHT pattern from day one.
# ------------------------------------------------------------
FAKE_USERS_DB = {
    "admin": {
        "username": "admin",
        "hashed_password": pwd_context.hash("password123"),
        "role": "admin",
    },
    "user": {
        "username": "user",
        "hashed_password": pwd_context.hash("demo456"),
        "role": "user",
    },
}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    asked_by: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    expires_in_minutes: int


class UserInfo(BaseModel):
    username: str
    role: str


def authenticate_user(username: str, password: str) -> dict | None:
    user = FAKE_USERS_DB.get(username)
    if not user:
        return None
    if not pwd_context.verify(password, user["hashed_password"]):
        return None
    return user


def create_access_token(data: dict) -> str:
    """Build + sign a JWT containing `data` plus an expiry claim."""
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    # jwt.encode() builds header.payload.signature and returns it as one string.
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme)) -> UserInfo:
    """
    A FastAPI DEPENDENCY: any route that adds
    `user: UserInfo = Depends(get_current_user)` to its signature
    automatically requires a valid Bearer token. FastAPI runs this
    function first, and only calls the route if it succeeds.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        # jwt.decode() verifies the SIGNATURE (using our SECRET_KEY)
        # and the expiry claim. Raises JWTError if either check fails.
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        # Covers: tampered signature, malformed token, AND expired token.
        raise credentials_exception

    user = FAKE_USERS_DB.get(username)
    if user is None:
        raise credentials_exception

    return UserInfo(username=user["username"], role=user["role"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/token", response_model=TokenResponse)
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """
    Standard OAuth2 "password flow" login endpoint. Accepts
    application/x-www-form-urlencoded `username` + `password`
    fields (this is what OAuth2PasswordRequestForm expects, and
    what FastAPI's /docs "Authorize" button uses automatically).
    """
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # `sub` (subject) is the JWT-standard claim name for "who is this
    # token about". We also stash the role for convenience.
    access_token = create_access_token(data={"sub": user["username"], "role": user["role"]})
    print(f"[auth] issued token for user={user['username']!r}, expires in {ACCESS_TOKEN_EXPIRE_MINUTES}min")

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in_minutes=ACCESS_TOKEN_EXPIRE_MINUTES,
    )


@app.get("/me", response_model=UserInfo)
def read_current_user(current_user: UserInfo = Depends(get_current_user)):
    """Protected route: just echoes back whoever the TOKEN says you are."""
    return current_user


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, current_user: UserInfo = Depends(get_current_user)):
    """Protected route: only reachable with a valid Bearer token."""
    print(f"[auth] {current_user.username} ({current_user.role}) asked: {payload.question!r}")

    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": payload.question}],
            temperature=0.7,
            max_tokens=500,
        )
        answer = completion.choices[0].message.content
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}")

    return AskResponse(answer=answer, asked_by=current_user.username)


if __name__ == "__main__":
    print("Starting demo13_auth on http://127.0.0.1:8007")
    print("Demo users: admin/password123, user/demo456")
    print("Get a token: POST /token (form data: username, password)")
    uvicorn.run("demo13_auth:app", host="127.0.0.1", port=8007, reload=True)
