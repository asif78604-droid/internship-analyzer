import os
import json
import time
import secrets
import re
import requests
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from google import genai
from google.genai import types

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your exact frontend domain once you have it
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
APP_SECRET = os.environ.get("APP_SECRET", "")
MODEL = "gemini-3.5-flash"
REQUEST_TIMEOUT = 20

MAX_LINKEDIN_CHARS = 4000
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9-]{1,39}$")  # GitHub's actual username rules

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# --- simple in-memory cache and rate limiter -------------------------------
# Note: on Vercel's serverless setup this resets whenever a new instance
# spins up, so it's a soft safety net, not a hard guarantee. Good enough for
# personal-scale use; a real database (e.g. hosted Postgres) would be needed
# to persist analysis history across cold starts - plain SQLite on Vercel
# gets wiped on every fresh instance, so it isn't used here.
_cache = {}
_cache_ttl = 3600

_request_log = []
_rate_limit_max = 10
_rate_limit_window = 3600


class AnalyzeRequest(BaseModel):
    github_username: str
    linkedin_text: str = ""
    target_role: str = "software engineering intern"
    target_tier: str = "top-tier (FAANG-level)"
    current_stack: str = ""

    @field_validator("github_username")
    @classmethod
    def validate_username(cls, v):
        v = v.strip().lstrip("@")
        if not USERNAME_PATTERN.match(v):
            raise ValueError("Not a valid GitHub username.")
        return v

    @field_validator("linkedin_text")
    @classmethod
    def validate_linkedin(cls, v):
        return v[:MAX_LINKEDIN_CHARS]


RUBRIC = """You are a Staff-level technical recruiter and hiring engineer screening candidates
for {target_tier} {target_role} positions. Base your judgment on well-established, publicly
known patterns of what makes candidates competitive at that level, NOT on any specific named
individual.

Be ruthless about separating two very different categories of project:

TUTORIAL-LEVEL (does not move the needle for top companies):
- To-do apps, weather apps, calculators, basic CRUD apps, portfolio websites, clones of
  well-known apps with no added complexity, anything that looks like it followed a tutorial
  step by step, projects with no README explaining a real problem being solved

RESUME-WORTHY (actually demonstrates engineering ability):
- Solves a real, non-obvious problem, even at small scale
- Shows understanding of tradeoffs: performance, scale, correctness, concurrency, data
  modeling, testing, or security considerations
- Non-trivial system design: multiple interacting components, edge case handling, real
  API usage, real database usage, tests
- Original contributions to real open-source projects (not just forks)
- Depth signals: tests, CI, thoughtful architecture, benchmarks, documented design decisions

Score honestly on a 0-100 scale based on real-world complexity (API usage, database usage,
tests, architecture) - a 0-40 range is normal and expected for someone early in their journey
with mostly tutorial-level work. Do not inflate scores to be encouraging.

Every project idea you suggest must solve a REAL business or user problem someone actually
has - not just be "technically complex" for its own sake. Prefer problems with a genuine
constraint: too much data, too many users, unreliable input, conflicting requirements, a real
deadline or cost pressure, and so on.

For every entry in topics_to_learn, also name ONE well-known, genuinely free learning resource
(a real, well-established resource - e.g. a specific freeCodeCamp course, MIT OpenCourseWare
course, official language/framework documentation, The Odin Project, CS50, a specific book
that's freely available online, NeetCode, or similar). Do not invent a resource or guess a
URL - name only resources you are confident actually exist and are free."""


def check_rate_limit():
    now = time.time()
    while _request_log and _request_log[0] < now - _rate_limit_window:
        _request_log.pop(0)
    if len(_request_log) >= _rate_limit_max:
        raise HTTPException(status_code=429, detail="Too many analyses this hour. Try again shortly.")
    _request_log.append(now)


def fetch_readme(username, repo_name, default_branch):
    """Best-effort README fetch. Tries the repo's actual default branch first,
    falls back to 'main' then 'master'. Returns None quietly on any failure -
    a missing README should never break the whole analysis."""
    branches_to_try = [b for b in [default_branch, "main", "master"] if b]
    seen = set()
    for branch in branches_to_try:
        if branch in seen:
            continue
        seen.add(branch)
        try:
            resp = requests.get(
                f"https://raw.githubusercontent.com/{username}/{repo_name}/{branch}/README.md",
                timeout=8,
            )
            if resp.status_code == 200:
                return resp.text[:1500]
        except requests.RequestException:
            continue
    return None


def call_gemini(prompt, response_schema, max_output_tokens=1500):
    if not client:
        raise HTTPException(status_code=500, detail="Server is missing GEMINI_API_KEY.")
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
                max_output_tokens=max_output_tokens,
            ),
        )
    except Exception:
        raise HTTPException(status_code=502, detail="Analysis service returned an error. Try again shortly.")

    try:
        return json.loads(response.text)
    except (json.JSONDecodeError, AttributeError):
        raise HTTPException(status_code=502, detail="Got an unreadable response. Try again.")


ANALYZE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "score": {"type": "INTEGER"},
        "one_line_verdict": {"type": "STRING"},
        "tutorial_level_repos": {"type": "ARRAY", "items": {"type": "STRING"}},
        "resume_worthy_repos": {"type": "ARRAY", "items": {"type": "STRING"}},
        "strengths": {"type": "ARRAY", "items": {"type": "STRING"}},
        "fixes": {"type": "ARRAY", "items": {"type": "STRING"}},
        "topics_to_learn": {"type": "ARRAY", "items": {"type": "STRING"}},
        "learning_resources": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "topic": {"type": "STRING"},
                    "resource_name": {"type": "STRING"},
                    "why": {"type": "STRING"},
                },
                "required": ["topic", "resource_name", "why"],
            },
        },
        "resume_worthy_project_ideas": {"type": "ARRAY", "items": {"type": "STRING"}},
        "open_source_suggestions": {"type": "ARRAY", "items": {"type": "STRING"}},
        "post_ideas": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": [
        "score", "one_line_verdict", "tutorial_level_repos", "resume_worthy_repos",
        "strengths", "fixes", "topics_to_learn", "learning_resources",
        "resume_worthy_project_ideas", "open_source_suggestions", "post_ideas",
    ],
}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest, x_app_secret: str = Header(default="")):
    if APP_SECRET and not secrets.compare_digest(x_app_secret, APP_SECRET):
        raise HTTPException(status_code=401, detail="Missing or invalid app secret.")

    username = req.github_username.strip()

    cached = _cache.get(username.lower())
    if cached and time.time() - cached[0] < _cache_ttl:
        return cached[1]

    check_rate_limit()

    try:
        user_resp = requests.get(f"https://api.github.com/users/{username}", timeout=REQUEST_TIMEOUT)
    except requests.Timeout:
        raise HTTPException(status_code=504, detail="GitHub took too long to respond. Try again.")
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not reach GitHub right now.")

    if user_resp.status_code == 404:
        raise HTTPException(status_code=404, detail="That GitHub username doesn't exist.")
    if not user_resp.ok:
        raise HTTPException(status_code=502, detail="GitHub returned an unexpected error.")
    user = user_resp.json()

    if not user.get("public_repos"):
        result = {
            "score": 0,
            "one_line_verdict": "No public repos found yet — nothing here for a recruiter to evaluate.",
            "tutorial_level_repos": [],
            "resume_worthy_repos": [],
            "strengths": [],
            "fixes": ["Push at least one real project publicly so there's something to show."],
            "topics_to_learn": ["Git and GitHub basics: creating and pushing a repo"],
            "learning_resources": [{
                "topic": "Git and GitHub basics: creating and pushing a repo",
                "resource_name": "GitHub's own Git Handbook / Hello World guide",
                "why": "official, free walkthrough of init, commit, push",
            }],
            "resume_worthy_project_ideas": [],
            "open_source_suggestions": [],
            "post_ideas": [],
            "profile": {
                "name": user.get("name") or user.get("login"),
                "avatar_url": user.get("avatar_url"),
                "public_repos": 0,
            },
        }
        return result

    try:
        repos_resp = requests.get(
            f"https://api.github.com/users/{username}/repos",
            params={"per_page": 100, "sort": "updated"},
            timeout=REQUEST_TIMEOUT,
        )
        repos = repos_resp.json() if repos_resp.ok else []
    except requests.RequestException:
        repos = []

    top_repos = [r for r in repos if not r.get("fork")][:8] or repos[:8]

    repo_summaries = []
    for r in top_repos:
        readme = fetch_readme(username, r.get("name", ""), r.get("default_branch"))
        repo_summaries.append({
            "name": r.get("name"),
            "description": r.get("description"),
            "language": r.get("language"),
            "stars": r.get("stargazers_count"),
            "forks": r.get("forks_count"),
            "fork": r.get("fork"),
            "updated_at": r.get("updated_at"),
            "topics": r.get("topics"),
            "readme_excerpt": readme,
        })

    languages = {}
    for r in repos:
        lang = r.get("language")
        if lang:
            languages[lang] = languages.get(lang, 0) + 1

    rubric = RUBRIC.format(target_tier=req.target_tier, target_role=req.target_role)
    stack_line = req.current_stack.strip() or ", ".join(languages.keys()) or "not specified"

    prompt = f"""{rubric}

GITHUB PROFILE:
Username: {user.get('login')}
Bio: {user.get('bio') or 'none'}
Public repos: {user.get('public_repos')}
Followers: {user.get('followers')}
Account created: {user.get('created_at')}

TOP REPOS (non-fork where possible, with README excerpts where available):
{json.dumps(repo_summaries, indent=2)}

LANGUAGE BREAKDOWN (repo counts):
{json.dumps(languages, indent=2)}

STATED CURRENT STACK: {stack_line}

LINKEDIN TEXT PROVIDED (may be empty):
{req.linkedin_text.strip() or '(nothing provided)'}

Produce 2-4 items per array (tutorial_level_repos and resume_worthy_repos can be empty arrays
if not applicable). learning_resources must have exactly one entry per item in
topics_to_learn, matching the "topic" field text exactly. Every point must be grounded in the
actual data given. resume_worthy_project_ideas is the most important field - make each idea
specific enough to start building today, name the real-world problem it solves, and explain
in one clause why it's more than a tutorial."""

    result = call_gemini(prompt, ANALYZE_SCHEMA, max_output_tokens=1800)

    result["profile"] = {
        "name": user.get("name") or user.get("login"),
        "avatar_url": user.get("avatar_url"),
        "public_repos": user.get("public_repos"),
    }

    _cache[username.lower()] = (time.time(), result)
    return result


class ExpandRequest(BaseModel):
    project_idea: str
    known_languages: list[str] = []

    @field_validator("project_idea")
    @classmethod
    def validate_idea(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("project_idea cannot be empty.")
        return v[:1000]


EXPAND_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "problem_statement": {"type": "STRING"},
        "why_non_trivial": {"type": "STRING"},
        "suggested_stack": {"type": "ARRAY", "items": {"type": "STRING"}},
        "architecture_overview": {"type": "STRING"},
        "build_milestones": {"type": "ARRAY", "items": {"type": "STRING"}},
        "what_to_highlight_on_resume": {"type": "STRING"},
        "stretch_goal": {"type": "STRING"},
    },
    "required": [
        "problem_statement", "why_non_trivial", "suggested_stack", "architecture_overview",
        "build_milestones", "what_to_highlight_on_resume", "stretch_goal",
    ],
}


@app.post("/api/expand-project")
def expand_project(req: ExpandRequest, x_app_secret: str = Header(default="")):
    if APP_SECRET and not secrets.compare_digest(x_app_secret, APP_SECRET):
        raise HTTPException(status_code=401, detail="Missing or invalid app secret.")

    check_rate_limit()

    languages_line = ", ".join(req.known_languages) if req.known_languages else "not specified"

    prompt = f"""A student preparing for competitive software internships (top-company bar,
e.g. Amazon/Google level) wants to build this project:

"{req.project_idea}"

Languages they already know: {languages_line}

Turn this into a concrete, buildable spec they could start on today. Be specific and
practical, not aspirational. Assume they're capable but need direction.
build_milestones should be ordered from a minimal working version to a more complete one -
each milestone should be independently achievable and testable."""

    return call_gemini(prompt, EXPAND_SCHEMA, max_output_tokens=1200)


@app.get("/api/health")
def health():
    return {"status": "ok", "gemini_configured": bool(GEMINI_API_KEY)}