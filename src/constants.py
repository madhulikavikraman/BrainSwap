"""Shared constants: backbone pins, benchmark schema, splits and default sizes."""

from types import MappingProxyType

MODELS = MappingProxyType({
    "pythia-160m": ("EleutherAI/pythia-160m-deduped", "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"),
    "pythia-410m": ("EleutherAI/pythia-410m-deduped", "c4fc8d586d62df497f1f9b69d66d3ca419992d3e"),
})
DEFAULT_MODEL = "pythia-160m"

TEXT_DATASET = "Salesforce/wikitext"
TEXT_DATASET_FILE = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
TEXT_DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
TEXT_MIN_BYTES = 80

DEV = "dev"
VAL = "val"
TEST_P1 = "test-p1"
TEST_P2 = "test-p2"
TEST_P3 = "test-p3"
SPLITS = (DEV, VAL, TEST_P1, TEST_P2, TEST_P3)
DEVELOPMENT_SPLITS = frozenset({DEV, VAL})
TEST_SPLIT_PLANS = MappingProxyType({TEST_P1: "p1", TEST_P2: "p2", TEST_P3: "p3"})
STREAMS_PER_SPLIT = 32

RELATIONS = ("city", "color", "sport")
CANDIDATES = MappingProxyType({
    "city": ("Paris", "London", "Berlin", "Rome", "Madrid", "Tokyo", "Moscow", "Cairo"),
    "color": ("red", "blue", "green", "yellow", "black", "white", "purple", "orange"),
    "sport": ("tennis", "golf", "soccer", "chess", "hockey", "baseball", "football", "rugby"),
})
CANONICAL_OBSERVATION = MappingProxyType({
    "city": "{s} lives in {v}.",
    "color": "{s}'s favorite color is {v}.",
    "sport": "{s} plays {v}.",
})
CANONICAL_QUESTION = MappingProxyType({
    "city": "{s} lives in",
    "color": "{s}'s favorite color is",
    "sport": "{s} plays",
})
PARAPHRASE_QUESTION = MappingProxyType({
    DEV: MappingProxyType({
        "city": "Q: Which city is {s}'s home? A:",
        "color": "Q: What color does {s} like best? A:",
        "sport": "Q: Which sport does {s} play? A:",
    }),
    VAL: MappingProxyType({
        "city": "Question: In what city does {s} live? Answer:",
        "color": "Question: What is {s}'s favorite color? Answer:",
        "sport": "Question: What sport does {s} play? Answer:",
    }),
    TEST_P1: MappingProxyType({
        "city": "{s} resides in the city of",
        "color": "The color {s} likes most is",
        "sport": "The sport {s} plays is",
    }),
    TEST_P2: MappingProxyType({
        "city": "Home city of {s}:",
        "color": "Favorite color of {s}:",
        "sport": "Sport played by {s}:",
    }),
    TEST_P3: MappingProxyType({
        "city": "If you visit {s}, you go to",
        "color": "Asked for a favorite color, {s} says",
        "sport": "On weekends {s} usually plays",
    }),
})
DEMONSTRATIONS = (
    "Brin lives in Lima.\nBrin lives in Lima.",
    "Tova plays polo.\nTova plays polo.",
)
CONTEXT_DEMONSTRATIONS = (
    ("Hesk plays judo.\nThe river freezes in early winter and thaws by late spring .\n"
     "Tova plays polo.\nWilm plays darts.", "Tova plays", "polo"),
    ("Brin lives in Lima.\nOstra lives in Quito.\nHesk lives in Oslo.\n"
     "The old mill was rebuilt after the fire of 1820 .", "Ostra lives in", "Quito"),
)
FRAMED_PREFIX = "Answer: "
PROMPT_FORMATS = ("canonical", "demos", "context_demos", "framed", "context_demos_framed")

NAME_SYLLABLES = ("ka", "lo", "mi", "ve", "ra", "tu", "ne", "si",
                  "po", "da", "fe", "zi", "bo", "gu", "ri", "sha")
NAME_LENGTH = 3

N_OBSERVATIONS = 400
N_TASK_SUBJECTS = 64
N_NUISANCE_SUBJECTS = 64
DISTRACTOR_SHARE = 0.5
TEXT_DISTRACTOR_SHARE = 0.5
NEW_SHARE_OF_NONCORRECTION = 0.85
NONCORRECTION_QUERY_PROB = 0.5
QUERY_DELAYS = (1, 20, 80)
MIN_CORRECTED_QUERIES = 40
CORRECTION_RATES = (0.0, 0.3)
NOISE_SHARES = (0.0, 0.5)
SHORT_N_OBSERVATIONS = 48

CAPACITY = 32
READ_K = 4
MAX_OBSERVATION_TOKENS = 32
MAX_OBSERVATION_BYTES = 160
READ_TOKEN_CAP = READ_K * MAX_OBSERVATION_TOKENS
TIMESTAMP_BYTES = 8

BM25_K1 = 1.2
BM25_B = 0.75
