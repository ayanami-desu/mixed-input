#!/usr/bin/env python3
"""Build clean Chinese + English pure-emoji lookup table (`config/emoji_map.tsv`).

Sources:
- Chinese mappings: `ml/build/rime-ice/opencc/emoji.txt` (curated Chinese phrases -> emoji).
- English mappings: Emojibase `en/compact.raw.json` (CLDR labels + tags) & Emojilib `emoji-en-US.json`.

Strict pure-emoji policy:
- Only Unicode standard pictographic emojis (excludes currency symbols `¥$€£`, `©®™`,
  skin-tone/hair components, standalone regional indicators, and non-emoji punctuation/text).
- Each key maps to at most 3 deduplicated pure emojis.
- ASCII keys are lowercased, length >= 2 (2-letter keys restricted to an explicit allowlist),
  with stopword/code-keyword filtering so common English/programming words do not spam emojis.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RIME_EMOJI = REPO_ROOT / "ml" / "build" / "rime-ice" / "opencc" / "emoji.txt"
DEFAULT_EMOJIBASE = Path("/tmp/emoji_build/emojibase_en.json")
DEFAULT_EMOJILIB = Path("/tmp/emoji_build/emojilib_en.json")
DEFAULT_OUTPUT = REPO_ROOT / "config" / "emoji_map.tsv"

MAX_EMOJIS_PER_KEY = 3

# Non-pictographic symbols historically listed in Unicode emoji tables that should be excluded
# under the "pure emoji only" rule.
EXCLUDED_BASE_CHARS: Set[str] = {
    "\u00A9",  # ©
    "\u00AE",  # ®
    "\u2122",  # ™
    "\u2139",  # ℹ
    "\u24C2",  # Ⓜ
}

# Only allow well-known 2-letter English keys that users intentionally expect emojis for.
ENGLISH_TWO_LETTER_ALLOWLIST: Set[str] = {
    "ok",
    "hi",
    "yo",
    "tv",
    "cd",
    "id",
    "wc",
    "dj",
    "vs",
    "cn",
    "us",
    "uk",
    "jp",
    "kr",
    "fr",
    "de",
    "gb",
    "eu",
    "ox",
    "ax",
}

# Common English stopwords, generic emoji-taxonomy nouns, and frequent programming keywords
# that should NOT trigger noisy emoji candidates unless explicitly curated below.
ENGLISH_BLOCKLIST: Set[str] = {
    # Pronouns / articles / prepositions / conjunctions / auxiliaries
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had", "her", "was",
    "one", "our", "out", "day", "get", "has", "him", "his", "how", "its", "may", "new", "now",
    "old", "see", "two", "way", "who", "did", "let", "put", "say", "she", "too", "use", "with",
    "that", "this", "from", "they", "have", "were", "been", "will", "would", "could", "should",
    "there", "their", "what", "when", "where", "which", "while", "about", "after", "before",
    "between", "into", "over", "under", "above", "below", "again", "then", "once", "here",
    "both", "each", "few", "more", "most", "other", "some", "such", "only", "own", "same",
    "than", "very", "just", "also", "even", "still", "back", "down", "onto",
    "upon", "without", "within", "through", "during", "around", "near", "far", "off",
    # Generic taxonomy / meta words in CLDR & emojilib
    "face", "person", "people", "human", "man", "woman", "boy", "girl", "male", "female",
    "gender", "skin", "tone", "light", "medium", "dark", "body", "part", "hand", "gesture",
    "emotion", "feeling", "expression", "smiley", "emoticon", "emoji", "character", "figure",
    "symbol", "sign", "icon", "mark", "shape", "color", "colour", "object", "thing", "item",
    "stuff", "nature", "animal", "food", "drink", "place", "travel", "sport", "game", "activity",
    "flag", "country", "nation", "letter", "number", "button", "square", "circle", "triangle",
    "diamond", "arrow", "line", "dot", "bar", "box", "card", "tool", "device", "machine",
    "vehicle", "building", "clothing", "wear", "wearing", "holding", "pointing", "showing",
    "facing", "looking", "making", "doing", "going", "coming", "taking", "giving", "using",
    "small", "large", "big", "little", "tiny", "huge", "tall", "short", "long", "wide", "narrow",
    "high", "low", "first", "second", "third", "last", "next", "prev", "front", "top", "bottom",
    "left", "right", "center", "middle", "side", "open", "closed", "close", "full", "empty",
    "good", "bad", "best", "worst", "great", "nice", "fine", "well", "real", "true", "false",
    "none", "zero", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey",
    "time", "year", "month", "week", "hour", "minute", "date", "today", "night", "morning",
    "work", "home", "life", "world", "city", "town", "room", "area", "zone", "spot", "site",
    "head", "hair", "mouth", "nose", "ears", "arm", "leg", "foot", "feet", "neck",
    "text", "word", "name", "title", "label", "note", "info", "information", "help", "free",
    "soon", "end", "start", "begin", "stop", "play", "pause", "skip", "repeat", "shuffle",
    "fast", "slow", "quick", "easy", "hard", "soft", "loud", "quiet", "clean", "dirty",
    "hot", "warm", "cold", "wet", "dry", "bright", "shiny", "glow", "spark",
    # Frequent programming / CLI / dev terms that would be annoying if mapped to random emojis
    "set", "map", "list", "dict", "tuple", "array", "vec", "str", "int", "float", "bool",
    "char", "byte", "void", "null", "nil", "nan", "self", "super", "class", "struct", "enum",
    "func", "def", "return", "yield", "import", "export", "module", "package", "const", "var",
    "async", "await", "try", "catch", "throw", "raise", "pass", "break", "continue", "match",
    "case", "switch", "default", "public", "private", "static", "final", "override", "mut",
    "ref", "ptr", "type", "alias", "trait", "impl", "interface", "protocol", "generic",
    "main", "init", "test", "spec", "mock", "stub", "build", "make", "run", "exec", "eval",
    "load", "save", "read", "write", "push", "pull", "fetch", "merge", "diff", "patch", "commit",
    "branch", "tag", "log", "logs", "trace", "debug", "error", "err", "warn", "fatal", "panic",
    "file", "dir", "path", "root", "node", "edge", "graph", "queue", "stack", "heap", "cache",
    "store", "state", "props", "event", "hook", "view", "page", "form", "input", "output",
    "query", "index", "table", "row", "col", "field", "value", "data", "json", "yaml", "xml",
    "html", "css", "http", "https", "url", "uri", "api", "rpc", "sql", "git", "ssh", "tls",
    "token", "auth", "user", "admin", "role", "scope", "limit", "count", "size", "length",
    "width", "height", "offset", "range", "span", "slice", "chunk", "batch", "stream", "pipe",
    "port", "host", "addr", "bind", "listen", "serve", "client", "server", "proxy", "route",
    "code", "script", "shell", "bash", "zsh", "env", "arg", "args", "opt", "opts",
    "conf", "config", "setup", "reset", "clear", "flush", "sync", "lock", "unlock",
    "wait", "join", "fork", "spawn", "kill", "exit", "ping", "pong", "echo", "print", "format",
    "parse", "encode", "decode", "hash", "verify", "check", "valid", "invalid",
    "add", "sub", "mul", "div", "mod", "min", "max", "sum", "avg", "mean", "sort", "filter",
    "find", "search", "replace", "split", "strip", "trim", "pad", "copy", "move", "remove",
    "delete", "drop", "create", "update", "insert", "select", "order", "group",
    "window", "frame", "layer", "panel", "menu", "tab", "grid", "cell", "slot",
    "focus", "blur", "click", "press", "drag", "hover", "scroll", "zoom", "scale",
    "app", "web", "net", "sys", "dev", "prod", "stage", "local", "remote", "global",
    "issue", "fix", "feat", "chore", "docs", "style", "refactor", "perf", "release", "version",
    "task", "job", "plan", "step", "goal", "rule", "mode", "kind", "level", "score", "rank",
    "point", "points", "block", "unit", "core", "base", "meta", "raw",
    "model", "train", "infer", "loss", "grad", "weight", "bias", "norm",
    "embed", "prompt", "agent", "skill", "memory", "context", "session", "request",
    "response", "reply", "status", "result", "report", "metric", "bench", "profile",
    "control", "entry", "lai",
}

# Curated high-signal English overrides: guarantees the canonical emoji appears first
# for everyday English chat/expression words (matching Apple keyboard intuition).
CURATED_ENGLISH_OVERRIDES: Dict[str, List[str]] = {
    "smile": ["😊", "😄", "🙂"],
    "smiling": ["😊", "😄"],
    "grin": ["😁", "😀"],
    "happy": ["😊", "😄", "🥳"],
    "joy": ["😂", "😄"],
    "laugh": ["😂", "🤣", "😆"],
    "laughing": ["😂", "🤣"],
    "lol": ["😂", "🤣"],
    "lmao": ["🤣", "😂"],
    "haha": ["😄", "😂", "😆"],
    "hehe": ["😆", "😏"],
    "rofl": ["🤣"],
    "wink": ["😉"],
    "blush": ["😊", "😳"],
    "shy": ["😳", "🥺"],
    "cute": ["🥺", "🥰", "🐱"],
    "love": ["❤️", "🥰", "😍"],
    "heart": ["❤️", "🩷", "💖"],
    "hearts": ["💕", "❤️", "💖"],
    "kiss": ["😘", "💋"],
    "hug": ["🤗", "🫂"],
    "cool": ["😎", "🆒"],
    "sunglasses": ["😎", "🕶️"],
    "cry": ["😢", "😭"],
    "crying": ["😭", "😢"],
    "sob": ["😭"],
    "sad": ["😢", "😔", "😞"],
    "tears": ["😢", "😭", "🥲"],
    "angry": ["😡", "😠", "💢"],
    "mad": ["😡", "😠"],
    "rage": ["🤬", "😡"],
    "upset": ["😠", "😞"],
    "annoyed": ["😒", "🙄"],
    "awkward": ["😅", "😬"],
    "sweat": ["😅", "😓", "💦"],
    "nervous": ["😬", "😰"],
    "scared": ["😱", "😨"],
    "fear": ["😱", "😨"],
    "shock": ["😱", "😲"],
    "shocked": ["😱", "🤯"],
    "surprised": ["😮", "😲"],
    "wow": ["😮", "🤯", "🤩"],
    "omg": ["😱", "🤯"],
    "mindblown": ["🤯"],
    "think": ["🤔"],
    "thinking": ["🤔"],
    "hmm": ["🤔"],
    "confused": ["😕", "🤔"],
    "shrug": ["🤷", "🤷‍♂️", "🤷‍♀️"],
    "facepalm": ["🤦", "🤦‍♂️", "🤦‍♀️"],
    "eyeroll": ["🙄"],
    "yawn": ["🥱"],
    "sleep": ["😴", "💤"],
    "sleepy": ["😪", "😴", "🥱"],
    "tired": ["😩", "🥱", "😴"],
    "zzz": ["💤", "😴"],
    "sick": ["🤒", "🤢", "🤮"],
    "vomit": ["🤮"],
    "dizzy": ["😵", "😵‍💫"],
    "freeze": ["🥶"],
    "freezing": ["🥶"],
    "sweating": ["🥵", "😓"],
    "nerd": ["🤓"],
    "clown": ["🤡"],
    "devil": ["😈", "👿"],
    "angel": ["😇"],
    "ghost": ["👻"],
    "skull": ["💀", "☠️"],
    "alien": ["👽"],
    "robot": ["🤖"],
    "poop": ["💩"],
    "ok": ["👌", "🆗"],
    "okay": ["👌", "👍"],
    "yes": ["✅", "👍"],
    "nope": ["❌", "🙅"],
    "thumbsup": ["👍"],
    "thumbsdown": ["👎"],
    "like": ["👍", "❤️"],
    "dislike": ["👎"],
    "clap": ["👏"],
    "applause": ["👏"],
    "bravo": ["👏", "🎉"],
    "hi": ["👋"],
    "hello": ["👋"],
    "hey": ["👋"],
    "bye": ["👋"],
    "goodbye": ["👋"],
    "pray": ["🙏"],
    "please": ["🙏", "🥺"],
    "thanks": ["🙏"],
    "thank": ["🙏"],
    "thx": ["🙏"],
    "sorry": ["🙏", "😔"],
    "cheers": ["🥂", "🍻"],
    "salute": ["🫡"],
    "respect": ["🫡"],
    "muscle": ["💪"],
    "strong": ["💪"],
    "victory": ["✌️", "🏆"],
    "peace": ["✌️", "☮️"],
    "handshake": ["🤝"],
    "deal": ["🤝"],
    "fingers": ["🤞", "✌️"],
    "luck": ["🍀", "🤞"],
    "lucky": ["🍀", "🤞"],
    "eyes": ["👀"],
    "brain": ["🧠"],
    "fire": ["🔥"],
    "lit": ["🔥"],
    "flame": ["🔥"],
    "sparkle": ["✨"],
    "sparkles": ["✨"],
    "star": ["⭐", "🌟", "✨"],
    "stars": ["✨", "🌟", "⭐"],
    "sun": ["☀️", "🌞"],
    "sunny": ["☀️"],
    "moon": ["🌙", "🌕"],
    "cloud": ["☁️"],
    "rain": ["🌧️", "☔"],
    "rainbow": ["🌈"],
    "snow": ["❄️", "☃️"],
    "snowflake": ["❄️"],
    "lightning": ["⚡"],
    "thunder": ["⚡", "⛈️"],
    "water": ["💧", "🌊"],
    "wave": ["👋", "🌊"],
    "ocean": ["🌊"],
    "flower": ["🌸", "🌹", "🌻"],
    "rose": ["🌹"],
    "cherry": ["🍒", "🌸"],
    "sakura": ["🌸"],
    "tree": ["🌳", "🌲"],
    "leaf": ["🍃", "🍂"],
    "plant": ["🪴", "🌱"],
    "cactus": ["🌵"],
    "cat": ["🐱", "🐈"],
    "kitty": ["🐱", "🐈"],
    "dog": ["🐶", "🐕"],
    "doge": ["🐶"],
    "puppy": ["🐶"],
    "panda": ["🐼"],
    "bear": ["🐻"],
    "fox": ["🦊"],
    "rabbit": ["🐰", "🐇"],
    "bunny": ["🐰"],
    "tiger": ["🐯", "🐅"],
    "lion": ["🦁"],
    "pig": ["🐷", "🐖"],
    "monkey": ["🐵", "🐒"],
    "chicken": ["🐔", "🍗"],
    "bird": ["🐦"],
    "duck": ["🦆"],
    "penguin": ["🐧"],
    "owl": ["🦉"],
    "eagle": ["🦅"],
    "frog": ["🐸"],
    "turtle": ["🐢"],
    "snake": ["🐍"],
    "dragon": ["🐉", "🐲"],
    "whale": ["🐳", "🐋"],
    "dolphin": ["🐬"],
    "shark": ["🦈"],
    "fish": ["🐟", "🐠"],
    "octopus": ["🐙"],
    "crab": ["🦀"],
    "shrimp": ["🦐"],
    "butterfly": ["🦋"],
    "bee": ["🐝"],
    "bug": ["🐛", "🐞"],
    "spider": ["🕷️"],
    "unicorn": ["🦄"],
    "horse": ["🐴", "🐎"],
    "cow": ["🐮", "🐄"],
    "sheep": ["🐑"],
    "wolf": ["🐺"],
    "deer": ["🦌"],
    "apple": ["🍎", "🍏"],
    "banana": ["🍌"],
    "peach": ["🍑"],
    "watermelon": ["🍉"],
    "strawberry": ["🍓"],
    "grape": ["🍇"],
    "grapes": ["🍇"],
    "lemon": ["🍋"],
    "avocado": ["🥑"],
    "mango": ["🥭"],
    "pineapple": ["🍍"],
    "coconut": ["🥥"],
    "tomato": ["🍅"],
    "carrot": ["🥕"],
    "corn": ["🌽"],
    "chili": ["🌶️"],
    "pepper": ["🌶️", "🫑"],
    "mushroom": ["🍄"],
    "bread": ["🍞"],
    "cheese": ["🧀"],
    "egg": ["🥚", "🍳"],
    "bacon": ["🥓"],
    "burger": ["🍔"],
    "fries": ["🍟"],
    "pizza": ["🍕"],
    "hotdog": ["🌭"],
    "taco": ["🌮"],
    "sushi": ["🍣"],
    "ramen": ["🍜"],
    "noodle": ["🍜"],
    "noodles": ["🍜"],
    "rice": ["🍚"],
    "dumpling": ["🥟"],
    "cake": ["🎂", "🍰"],
    "birthday": ["🎂", "🎉"],
    "cookie": ["🍪"],
    "cookies": ["🍪"],
    "chocolate": ["🍫"],
    "candy": ["🍬"],
    "donut": ["🍩"],
    "icecream": ["🍦", "🍨"],
    "coffee": ["☕"],
    "tea": ["🍵", "🧋"],
    "boba": ["🧋"],
    "milk": ["🥛"],
    "beer": ["🍺", "🍻"],
    "wine": ["🍷"],
    "cocktail": ["🍸", "🍹"],
    "champagne": ["🍾", "🥂"],
    "party": ["🎉", "🥳"],
    "congrats": ["🎉", "🥳", "👏"],
    "congratulations": ["🎉", "🥳"],
    "celebrate": ["🎉", "🥳"],
    "balloon": ["🎈"],
    "gift": ["🎁"],
    "present": ["🎁"],
    "christmas": ["🎄", "🎅"],
    "halloween": ["🎃", "👻"],
    "pumpkin": ["🎃"],
    "fireworks": ["🎆"],
    "trophy": ["🏆"],
    "medal": ["🏅", "🥇"],
    "winner": ["🏆", "🥇"],
    "crown": ["👑"],
    "king": ["👑", "🤴"],
    "queen": ["👑", "👸"],
    "gem": ["💎"],
    "diamond": ["💎"],
    "ring": ["💍"],
    "money": ["💰", "💸", "💵"],
    "cash": ["💵", "💰"],
    "rich": ["💰", "🤑"],
    "rocket": ["🚀"],
    "launch": ["🚀"],
    "ship": ["🚢", "🚀"],
    "plane": ["✈️"],
    "airplane": ["✈️"],
    "flight": ["✈️"],
    "car": ["🚗"],
    "taxi": ["🚕"],
    "bus": ["🚌"],
    "train": ["🚆", "🚄"],
    "subway": ["🚇"],
    "bike": ["🚲"],
    "bicycle": ["🚲"],
    "anchor": ["⚓"],
    "earth": ["🌍", "🌎", "🌏"],
    "globe": ["🌐", "🌍"],
    "mountain": ["⛰️", "🏔️"],
    "beach": ["🏖️"],
    "island": ["🏝️"],
    "camping": ["🏕️"],
    "house": ["🏠"],
    "office": ["🏢"],
    "hospital": ["🏥"],
    "school": ["🏫"],
    "hotel": ["🏨"],
    "music": ["🎵", "🎶"],
    "song": ["🎵", "🎶"],
    "guitar": ["🎸"],
    "piano": ["🎹"],
    "microphone": ["🎤"],
    "headphones": ["🎧"],
    "movie": ["🎬", "🍿"],
    "cinema": ["🎬", "🍿"],
    "popcorn": ["🍿"],
    "camera": ["📷", "📸"],
    "photo": ["📷", "🖼️"],
    "video": ["📹", "🎬"],
    "phone": ["📱", "☎️"],
    "iphone": ["📱"],
    "laptop": ["💻"],
    "computer": ["💻", "🖥️"],
    "keyboard": ["⌨️"],
    "mouse": ["🖱️", "🐭"],
    "battery": ["🔋"],
    "bulb": ["💡"],
    "idea": ["💡"],
    "book": ["📖", "📚"],
    "books": ["📚"],
    "pencil": ["✏️"],
    "pen": ["🖊️", "✒️"],
    "memo": ["📝"],
    "calendar": ["📅"],
    "clock": ["🕒", "⏰"],
    "alarm": ["⏰"],
    "hourglass": ["⏳"],
    "mail": ["📧", "✉️"],
    "email": ["📧"],
    "envelope": ["✉️"],
    "package": ["📦"],
    "key": ["🔑"],
    "wrench": ["🔧"],
    "hammer": ["🔨"],
    "gear": ["⚙️"],
    "magnet": ["🧲"],
    "bomb": ["💣"],
    "boom": ["💥", "💣"],
    "explosion": ["💥"],
    "shield": ["🛡️"],
    "sword": ["⚔️", "🗡️"],
    "pill": ["💊"],
    "syringe": ["💉"],
    "bandage": ["🩹"],
    "warning": ["⚠️"],
    "alert": ["🚨", "⚠️"],
    "siren": ["🚨"],
    "danger": ["⚠️", "☠️"],
    "pin": ["📌", "📍"],
    "pushpin": ["📌"],
    "bell": ["🔔"],
    "megaphone": ["📣"],
    "chart": ["📈", "📊"],
    "stonks": ["📈"],
    "soccer": ["⚽"],
    "football": ["⚽", "🏈"],
    "basketball": ["🏀"],
    "tennis": ["🎾"],
    "baseball": ["⚾"],
    "golf": ["⛳"],
    "bowling": ["🎳"],
    "swimming": ["🏊"],
    "running": ["🏃"],
    "yoga": ["🧘"],
    "chess": ["♟️"],
    "dice": ["🎲"],
    "gaming": ["🎮"],
    "controller": ["🎮"],
    "art": ["🎨"],
    "palette": ["🎨"],
    "magic": ["✨", "🪄"],
    "wand": ["🪄"],
    "crystal": ["🔮"],
    "ufo": ["🛸"],
    "target": ["🎯"],
    "bullseye": ["🎯"],
    "hundred": ["💯"],
    "sos": ["🆘"],
    "atm": ["🏧"],
    "wc": ["🚾"],
    "wifi": ["🛜"],
    "dna": ["🧬"],
    "microscope": ["🔬"],
    "telescope": ["🔭"],
    "satellite": ["🛰️"],
    "umbrella": ["☂️", "☔"],
    "glasses": ["👓", "🕶️"],
    "backpack": ["🎒"],
    "shoe": ["👟", "👞"],
    "shirt": ["👕"],
    "dress": ["👗"],
    "hat": ["🎩", "🧢"],
    "lipstick": ["💄"],
    "scissors": ["✂️"],
    "paperclip": ["📎"],
    "trash": ["🗑️"],
    "recycle": ["♻️"],
    "plug": ["🔌"],
    "flashlight": ["🔦"],
    "candle": ["🕯️"],
    "compass": ["🧭"],
    "stopwatch": ["⏱️"],
    "china": ["🇨🇳"],
    "japan": ["🇯🇵"],
    "korea": ["🇰🇷"],
    "usa": ["🇺🇸"],
    "america": ["🇺🇸"],
    "france": ["🇫🇷"],
    "germany": ["🇩🇪"],
    "italy": ["🇮🇹"],
    "spain": ["🇪🇸"],
    "canada": ["🇨🇦"],
    "australia": ["🇦🇺"],
    "brazil": ["🇧🇷"],
    "india": ["🇮🇳"],
    "python": ["🐍"],
    "rust": ["🦀"],
}

# Offensive / noisy Chinese keys to omit from rime-ice.
RIME_KEY_BLOCKLIST: Set[str] = {
    "nmsl",
    "a",
    "b",
    "o",
    "p",
    "ab",
    "ng",
    "vs.",
    "tm",
    "copyright",
    "registered",
    "abcd",
    "abc",
}


def build_valid_emoji_set(emojibase_rows: Sequence[dict]) -> Tuple[Set[str], Dict[str, str], Dict[str, dict]]:
    """Build strict set of pure pictographic emojis from emojibase."""
    valid_exact: Set[str] = set()
    valid_norm: Dict[str, str] = {}
    meta_by_emoji: Dict[str, dict] = {}
    for row in emojibase_rows:
        group = row.get("group")
        # Exclude regional indicator letters (group None) and skin-tone/hair components (group 2).
        if group is None or group == 2:
            continue
        uni = row.get("unicode", "")
        if not uni:
            continue
        stripped = uni.replace("\ufe0f", "")
        if stripped in EXCLUDED_BASE_CHARS:
            continue
        # Exclude keycap sequences like 0️⃣..9️⃣ #️⃣ *️⃣ from auto-suggestions to keep pure pictographs clean.
        if "\u20e3" in uni:
            continue
        valid_exact.add(uni)
        valid_norm[stripped] = uni
        meta_by_emoji[uni] = row
    return valid_exact, valid_norm, meta_by_emoji


def is_valid_pure_emoji(tok: str, valid_exact: Set[str], valid_norm: Dict[str, str]) -> str | None:
    """Return canonical emoji string if `tok` is a valid pure emoji, else None."""
    if not tok:
        return None
    if tok in valid_exact:
        return tok
    stripped = tok.replace("\ufe0f", "")
    if stripped in valid_norm:
        return valid_norm[stripped]
    return None


def dedup_append(dst: List[str], emoji: str, limit: int = MAX_EMOJIS_PER_KEY) -> None:
    if len(dst) >= limit:
        return
    norm = emoji.replace("\ufe0f", "")
    for existing in dst:
        if existing.replace("\ufe0f", "") == norm:
            return
    dst.append(emoji)


def is_clean_english_word(word: str) -> bool:
    if not word.isascii() or not word.isalpha():
        return False
    w = word.lower()
    if len(w) < 2 or len(w) > 20:
        return False
    if len(w) == 2 and w not in ENGLISH_TWO_LETTER_ALLOWLIST:
        return False
    if w in ENGLISH_BLOCKLIST:
        return False
    return True


def build_emoji_map(
    rime_emoji_path: Path,
    emojibase_path: Path,
    emojilib_path: Path,
) -> Dict[str, List[str]]:
    emojibase_rows = json.loads(emojibase_path.read_text(encoding="utf-8"))
    emojilib_data = json.loads(emojilib_path.read_text(encoding="utf-8"))
    valid_exact, valid_norm, meta_by_emoji = build_valid_emoji_set(emojibase_rows)

    merged: Dict[str, List[str]] = {}

    # 1. Chinese (and clean non-blocklisted) entries from rime-ice.
    rime_cn_count = 0
    for line in rime_emoji_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "\t" not in line:
            continue
        key, rhs = line.split("\t", 1)
        key = key.strip()
        if not key:
            continue
        if key.isascii():
            # Let English curation + emojibase/emojilib handle ASCII keys cleanly.
            continue
        if key.lower() in RIME_KEY_BLOCKLIST:
            continue
        emojis: List[str] = []
        for tok in rhs.split(" "):
            if tok == key:
                continue
            canon = is_valid_pure_emoji(tok, valid_exact, valid_norm)
            if canon is not None:
                dedup_append(emojis, canon)
        if emojis:
            merged[key] = emojis
            rime_cn_count += 1

    # 2. Curated English overrides first (highest quality & canonical order).
    en_candidates: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)

    # Prefer smiley/gesture/animal/food/nature/activity/object groups over symbol/flag groups.
    group_priority = {
        0: 0,  # smileys & emotion
        1: 1,  # people & body
        3: 2,  # animals & nature
        4: 2,  # food & drink
        6: 3,  # activities
        5: 4,  # travel & places
        7: 4,  # objects
        8: 6,  # symbols
        9: 7,  # flags
    }

    # 3. Extract English keywords from emojibase (official CLDR labels & tags).
    for row in emojibase_rows:
        uni = row.get("unicode", "")
        canon = is_valid_pure_emoji(uni, valid_exact, valid_norm)
        if canon is None:
            continue
        grp = row.get("group", 8)
        order = int(row.get("order", 9999))
        gp = group_priority.get(grp, 8)
        label = str(row.get("label", "")).strip().lower()

        # Exact single-word CLDR label (e.g. "rocket", "pizza", "volcano", "penguin").
        if is_clean_english_word(label):
            en_candidates[label].append((0, gp * 10000 + order, canon))

        # Country flag exact single-word name: "flag: japan" -> "japan"
        if label.startswith("flag: "):
            country = label[len("flag: "):].strip()
            if is_clean_english_word(country):
                en_candidates[country].append((1, order, canon))

        # Strip common suffixes like " face" -> "dog face" -> "dog"
        for suffix in (" face", " heart", " hand"):
            if label.endswith(suffix):
                stem = label[: -len(suffix)].strip()
                if is_clean_english_word(stem):
                    en_candidates[stem].append((1, gp * 10000 + order, canon))

        # Official CLDR tags (only single clean words, lower priority than exact labels)
        for tag in row.get("tags") or []:
            t = str(tag).strip().lower()
            if is_clean_english_word(t):
                # Avoid letting flags or esoteric symbols hijack everyday English words via tags.
                if grp in (8, 9):
                    continue
                en_candidates[t].append((3, gp * 10000 + order, canon))

    # 4. Extract high-signal colloquial keywords from emojilib (first 4 non-slug tags).
    for raw_emoji, keywords in emojilib_data.items():
        canon = is_valid_pure_emoji(raw_emoji, valid_exact, valid_norm)
        if canon is None:
            continue
        meta = meta_by_emoji.get(canon, {})
        grp = meta.get("group", 8)
        order = int(meta.get("order", 9999))
        gp = group_priority.get(grp, 8)
        if grp in (8, 9):
            continue
        for idx, kw in enumerate(keywords[:6]):
            w = str(kw).strip().lower()
            if "_" in w or " " in w or "-" in w:
                continue
            if is_clean_english_word(w):
                tier = 2 if idx <= 2 else 4
                en_candidates[w].append((tier, gp * 10000 + order, canon))

    # Materialize English mappings: curated overrides take priority, then ranked candidates.
    en_count = 0
    for key, overrides in CURATED_ENGLISH_OVERRIDES.items():
        k = key.lower()
        clean_list: List[str] = []
        for e in overrides:
            canon = is_valid_pure_emoji(e, valid_exact, valid_norm)
            if canon is not None:
                dedup_append(clean_list, canon)
        if clean_list:
            merged[k] = clean_list
            en_count += 1

    for key, scored_list in en_candidates.items():
        if key in merged:
            continue
        # Only keep a word if it has a strong direct match (tier <= 2) OR maps to <= 6 emojis
        # (prevents overly broad tags like "nature" or "happy_things" from attaching random emojis).
        scored_list.sort(key=lambda x: (x[0], x[1]))
        unique_emojis: List[str] = []
        best_tier = scored_list[0][0]
        distinct_total = len({e.replace("\ufe0f", "") for _, _, e in scored_list})
        if best_tier >= 3 and distinct_total > 5:
            continue
        for tier, _, emoji in scored_list:
            if best_tier <= 1 and tier >= 3 and len(unique_emojis) >= 1:
                break
            dedup_append(unique_emojis, emoji)
            if len(unique_emojis) >= MAX_EMOJIS_PER_KEY:
                break
        if unique_emojis:
            merged[key] = unique_emojis
            en_count += 1

    print(
        f"Built emoji map: {len(merged)} total keys ({rime_cn_count} Chinese + {en_count} English)",
        file=sys.stderr,
    )
    return merged


def write_tsv(mapping: Dict[str, List[str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic order: ASCII keys sorted first, then non-ASCII keys sorted.
    sorted_keys = sorted(mapping.keys(), key=lambda k: (0 if k.isascii() else 1, k))
    lines = [f"{k}\t{' '.join(mapping[k])}" for k in sorted_keys]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MixedInput pure-emoji map TSV.")
    parser.add_argument("--rime-emoji", type=Path, default=DEFAULT_RIME_EMOJI)
    parser.add_argument("--emojibase", type=Path, default=DEFAULT_EMOJIBASE)
    parser.add_argument("--emojilib", type=Path, default=DEFAULT_EMOJILIB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    mapping = build_emoji_map(args.rime_emoji, args.emojibase, args.emojilib)
    write_tsv(mapping, args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
