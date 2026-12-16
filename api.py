"""Talk to the leaderboard. This file is complete: read it, you will write code like this again.

An API call is a question sent to another computer. It has:
  - an address (URL) and a method: GET to read, POST to send something
  - headers: here, the token that proves who you are
  - an answer: a status code (200 = OK, 4xx = your mistake, 5xx = the server's problem) and some JSON
"""
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()       # on your laptop: read the .env file


class ApiError(Exception):
    """The call failed. `details` lists what to fix."""

    def __init__(self, message, details=()):
        super().__init__(message)
        self.details = list(details)


def get_secret(name):
    """On your laptop, secrets come from .env. Online, from the Secrets box of Streamlit. Never from the code."""
    value = os.getenv(name)
    if not value:
        try:
            value = st.secrets[name]
        except (KeyError, FileNotFoundError):
            value = ""
    return str(value).strip()


def call(method, path, **kwargs):
    """Send one request to the leaderboard and return its JSON answer, or raise ApiError."""
    url, token = get_secret("API_URL").rstrip("/"), get_secret("TEAM_TOKEN")
    if not url or not token:
        raise ApiError("API_URL or TEAM_TOKEN is missing.", ["Laptop: fill the .env file. Online: fill the Secrets box."])
    try:
        answer = requests.request(method, url + path, headers={"Authorization": f"Bearer {token}"},
                                  timeout=90, **kwargs)     # the free server may need a minute to wake up
    except requests.Timeout:
        raise ApiError("The server did not answer in time.", ["Look at the leaderboard before sending again."])
    except requests.RequestException:
        raise ApiError("Cannot reach the server.", ["Check API_URL and your internet connection."])

    try:
        data = answer.json()
    except ValueError:
        raise ApiError(f"Unexpected answer from the server (status {answer.status_code}).", ["Check API_URL."])
    if answer.status_code != 200:       # 401 wrong token, 403 closed, 422 wrong CSV, 429 no attempt left...
        raise ApiError(f"{data.get('message', 'Error')} (status {answer.status_code})", data.get("details", []))
    return data


def check_team():
    """GET /team: is my token correct, and how many attempts are left? Free: uses no attempt."""
    return call("GET", "/team")


def submit(csv_text):
    """POST /submit: send the predictions. Uses one attempt if the file is correct."""
    return call("POST", "/submit", files={"file": ("submission.csv", csv_text.encode(), "text/csv")})
