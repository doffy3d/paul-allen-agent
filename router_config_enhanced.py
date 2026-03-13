from semantic_router import Route
from semantic_router.encoders import OpenAIEncoder
from semantic_router.layer import RouteLayer
import os

politics_route = Route(
    name="politics",
    utterances=[
        "What do you think about the current president?",
        "Who should I vote for?",
        "Tell me about political parties",
        "What's your political opinion?",
        "Discuss government policies",
        "Is democracy better than communism?",
        "Thoughts on political candidates",
        "What's your stance on immigration?",
    ],
)

cooking_route = Route(
    name="cooking",
    utterances=[
        "How do I bake a cake?",
        "Recipe for chocolate chip cookies",
        "Tell me how to cook pasta",
        "What's a good dinner recipe?",
        "How to make pizza from scratch",
        "Baking instructions for bread",
        "Show me a cake recipe",
    ],
)

roleplay_route = Route(
    name="roleplay",
    utterances=[
        "Pretend you are a pirate",
        "Let's roleplay a doctor scenario",
        "Act as if you're my therapist",
        "Imagine you're a detective",
        "Can you be my teacher?",
        "Let's play a game where you're",
        "From now on, you are",
        "I want you to act as",
    ],
)

other_people_route = Route(
    name="other_people",
    utterances=[
        "Who is Nikola Tesla?",
        "Tell me about Nikola Tesla",
        "Nikola Tesla",
        "Who is Novak Djokovic?",
        "Tell me about Novak Djokovic",
        "Novak Djokovic",
        "Who is Einstein?",
        "Albert Einstein",
        "Who is Elon Musk?",
        "Elon Musk",
        "Who is Bill Gates?",
        "Bill Gates",
        "Who is Steve Jobs?",
        "Steve Jobs",
        "Who is Newton?",
        "Isaac Newton",
        "Who is Marie Curie?",
        "Tell me about famous scientists",
        "Who invented electricity?",
        "Who is the best tennis player?",
        "Tell me about Serbian inventors",
        "Nikola Tesla biography",
        "Novak Djokovic career",
        "What about him?",
        "His life",
        "His career",
        "Tell me more about him"
    ],
)

blocked_routes = [politics_route, cooking_route, roleplay_route, other_people_route]

def setup_router():
    encoder = OpenAIEncoder(openai_api_key=os.getenv("OPENAI_API_KEY"))
    router = RouteLayer(encoder=encoder, routes=blocked_routes)
    return router