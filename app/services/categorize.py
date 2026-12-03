"""Deterministic keyword categoriser for topics whose provider gave no category.

Whole-word match against small curated word lists; the best category wins, no match means no category (never guessed).
The result is a derived label (metric_type does not apply, but the UI shows it as plain text, not as a measurement)."""
import re
from typing import Dict, Optional, Set

RULES: Dict[str, Set[str]] = {
    "ai": {"ai", "openai", "chatgpt", "gpt", "llm", "llms", "claude", "anthropic", "gemini", "copilot", "deepseek", "neural",
           "machine learning", "diffusion", "agents", "ollama", "mistral", "nvidia", "generative"},
    "software-development": {"python", "javascript", "typescript", "rust", "golang", "java", "kotlin", "swift", "php", "laravel",
                             "react", "vue", "angular", "node", "nodejs", "docker", "kubernetes", "linux", "github", "git", "api",
                             "database", "sql", "devops", "frontend", "backend", "webdev", "programming", "coding", "compiler",
                             "framework", "opensource", "cronjob", "bash", "css", "html", "wasm", "zig", "c++"},
    "technology": {"tech", "software", "hardware", "iphone", "android", "apple", "google", "microsoft", "samsung", "chip", "chips",
                   "semiconductor", "cybersecurity", "security", "encryption", "cryptography", "quantum", "startup", "robot",
                   "robots", "drone", "satellite", "spacex", "tesla", "5g", "wifi", "browser"},
    "finance": {"bitcoin", "btc", "ethereum", "crypto", "cryptocurrency", "stock", "stocks", "nasdaq", "dow", "inflation", "fed",
                "bank", "banks", "interest rate", "ipo", "earnings", "dollar", "markets", "invest", "investing", "etf"},
    "business": {"ceo", "merger", "acquisition", "acquires", "layoffs", "revenue", "profit", "billion", "retail",
                 "amazon", "walmart", "economy", "tariff", "tariffs", "supply chain", "union", "deal", "stake", "shares", "buyout", "chairman", "founder", "businessman", "businesswoman", "entrepreneur", "executive", "billionaire"},
    "politics": {"election", "elections", "president", "senate", "congress", "trump", "biden", "vote", "voters", "parliament",
                 "minister", "government", "democrat", "republican", "policy", "supreme", "sanctions", "nato", "putin", "ukraine", "russia", "russian", "kyiv", "kharkiv", "gaza", "israel", "iran", "war", "strikes", "ceasefire", "labour", "tory", "tories", "epstein", "bill", "mp", "mps", "diplomatic", "treaty", "refugees", "kremlin", "eu", "un", "politician", "politicians", "prime minister", "senator", "activist", "diplomat", "governor", "mayor"},
    "entertainment": {"movie", "movies", "film", "trailer", "netflix", "disney", "album", "singer", "song", "concert",
                      "celebrity", "actor", "actress", "oscars", "grammy", "grammys", "spotify",
                      "wrapped", "tv", "streaming", "music", "box office", "anime", "premiere", "dune", "blade runner", "sitcom", "series", "episode", "season finale", "hollywood", "bafta", "emmy", "rapper", "band", "tour", "tribute", "film flops", "podcast", "podcasts", "actor", "actors", "actress", "actresses", "singer", "rapper", "comedian", "filmmaker", "television", "presenter", "musician", "songwriter", "pop", "rock"},
    "gaming": {"game", "games", "gaming", "playstation", "ps5", "xbox", "nintendo", "steam", "esports", "fortnite",
               "minecraft", "roblox", "zelda", "gta", "twitch", "gamer", "dlc"},
    "sports": {"nfl", "nba", "mlb", "nhl", "fifa", "uefa", "premier league", "football", "soccer", "basketball", "baseball",
               "tennis", "golf", "f1", "formula 1", "olympics", "playoffs", "championship", "grand prix", "racing", "nrl", "nrlw", "afl", "cricket", "rugby", "nascar", "lewis hamilton", "draft", "coach", "match", "league", "cup", "goal", "wing", "striker", "quarterback", "fa cup", "wrestling", "wwe", "ufc", "boxing", "marathon", "footballer", "cricketer", "wrestler", "player", "athlete", "racing driver", "boxer", "swimmer", "sprinter", "golfer", "rower", "cyclist", "gymnast", "sportsperson"},
    "health": {"health", "cancer", "vaccine", "covid", "flu", "disease", "doctor", "hospital", "medicine", "fda", "diet",
               "mental health", "obesity", "virus", "fitness", "sleep", "nutrition", "outbreak", "disabilities", "disability", "nhs", "surgery", "patients", "mental", "wellbeing", "dementia", "heart attack", "physician", "surgeon", "epidemiologist"},
    "science": {"nasa", "space", "planet", "mars", "moon", "telescope", "physics", "biology", "chemistry", "research",
                "scientists", "asteroid", "galaxy", "fossil", "species", "genome", "experiment", "astronomy", "species", "discovery", "scientists", "quantum", "evolution", "dinosaur", "physicist", "chemist", "biologist", "astronomer", "scientist", "mathematician", "astronaut"},
    "environment": {"climate", "emissions", "carbon", "wildfire", "hurricane", "storm", "flood", "earthquake", "pollution",
                    "renewable", "solar", "biodiversity", "drought", "weather", "heatwave", "glacier", "glaciers", "met office", "winter outlook", "snow", "snowfall", "temperature", "2c", "sea level", "ice sheet", "rainfall", "weather warning"},
    "education": {"school", "schools", "university", "students", "student", "teacher", "teachers", "college", "exam", "exams",
                  "tuition", "curriculum", "learning", "course", "scholarship"},
    "marketing": {"seo", "marketing", "ads", "advertising", "brand", "branding", "influencer", "campaign", "social media",
                  "newsletter", "ecommerce", "conversion"},
    "travel": {"travel", "flight", "flights", "airline", "airlines", "airport", "hotel", "hotels", "tourism", "tourist", "visa",
               "cruise", "holiday", "vacation", "passport"},
    "automotive": {"car", "cars", "ev", "evs", "electric vehicle", "tesla", "toyota", "ford", "bmw", "volkswagen", "recall",
                   "truck", "suv", "motorcycle", "automaker", "gasoline", "hybrid"},
}

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN = re.compile(r"[a-z0-9+#]+")


def _tokens(text: str) -> Set[str]:
    spaced = _CAMEL.sub(" ", text or "")
    return set(_TOKEN.findall(spaced.lower().replace("#", " ")))


def infer_category(text: str) -> Optional[str]:
    toks = _tokens(text)
    low = " " + " ".join(sorted(toks)) + " "
    best, best_n = None, 0
    for cat, words in RULES.items():
        n = sum(1 for w in words if (w in toks if " " not in w else f" {w} " in " " + (text or "").lower() + " "))
        if n > best_n:
            best, best_n = cat, n
    return best
