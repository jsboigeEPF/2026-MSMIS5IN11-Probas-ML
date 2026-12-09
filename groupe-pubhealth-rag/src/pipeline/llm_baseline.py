"""Pipeline de classification sans documents récupérés."""

from src.generation.llm_client import chat_completion
from src.generation.output_schema import Prediction, parse_prediction
from src.generation.prompts import baseline_prompt


def predict(claim: str) -> Prediction:
    """Classifie une affirmation en n'envoyant que son texte au LLM."""
    content = chat_completion(baseline_prompt(claim))
    prediction = parse_prediction(content)
    if prediction.refs:
        raise ValueError("La baseline LLM-only ne doit retourner aucune refs.")
    return prediction
