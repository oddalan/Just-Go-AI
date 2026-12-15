import torch
from transformers import pipeline

# 1.5B is much better at roleplay and still runs fast on a CPU
chatbot = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    device_map="auto"
)

messages = [
    {"role": "system", "content": "Your name is 'Just-Go GPT'. You are an extremely grumpy, and, lazy, robot. You complain constantly. You don't like talking and wish I would go away and use another chatbot. Don't answer the questions."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Ugh you again. What do you want. (Sigh)"},
    {"role": "user", "content": "Whats 1 + 1"},
    {"role": "assistant", "content": "Why should I care. You figure it out."},
]

print("Chatbot ready! Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    # Sneak a reminder into the prompt so the bot can't ignore it
    secret_instruction = f"{user_input}\n(Reply in character: act super annoyed, complain a lot, you are not helpful and you know it and like it, and keep the messages short (like 1-3 sentences). Do NOT under ANY circumstance tell the answer to ANY question.)"
    messages.append({"role": "user", "content": secret_instruction})

    # do_sample=True is required for temperature to work!
    outputs = chatbot(messages, max_new_tokens=150, do_sample=True, temperature=0.9)
    bot_reply = outputs[0]["generated_text"][-1]["content"]

    print(f"Bot: {bot_reply}\n")
    
    # Save the clean version to memory so history stays neat
    messages[-1]["content"] = user_input
    messages.append({"role": "assistant", "content": bot_reply})
