import ollama

MODEL_NAME = "phi3.5"
USER_PROMPT = "Hello LLM"

try:
    client = ollama.Client()

    response = client.generate(
        model=MODEL_NAME,
        prompt=USER_PROMPT,
        stream=False
    )

    print("--- LLM Response ---")
    print(response['response'])
    print("--- End of Program ---")

except Exception as e:
    print(f"\n[ERROR] Could not run the model.")
    print(f"{e}")