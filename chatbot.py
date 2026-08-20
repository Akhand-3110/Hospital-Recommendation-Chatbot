import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
import pandas as pd

# -------------------------------
# 1. Setup
# -------------------------------
CHROMA_PATH = "chroma_db"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------------
# 2. Prepare Database
# -------------------------------
def prepare_db():
    if os.path.exists(CHROMA_PATH):
        return Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    df = pd.read_csv("full_regency_dataset.csv")
    texts = []
    for _, row in df.iterrows():
        text = f"{row['Name']} is a {row['Specialization']} who treats {row['Disease']} with OPD timing {row['Timing']}."
        texts.append(text)

    db = Chroma.from_texts(
        texts,
        embeddings,
        persist_directory=CHROMA_PATH
    )

    return db


# -------------------------------
# 3. Format Output (Dynamic)
# -------------------------------
def format_doctor(context):
    parts = context.split(" is ")

    name = parts[0].strip()

    # Extract specialization
    spec = parts[1].split(" who")[0].strip().capitalize()

    # Extract timing
    if "OPD timing" in context:
        timing = context.split("OPD timing")[-1].strip()
    else:
        timing = "Timing not available"

    return f"{name} ({spec}) - {timing}"


# -------------------------------
# 4. Initialize
# -------------------------------
db = prepare_db()

llm = OllamaLLM(model="tinyllama", temperature=0.1)

print("\n--- Doctor Recommendation System Active ---")
print("(Type 'exit' to quit)\n")

# -------------------------------
# 5. Chat Loop
# -------------------------------
while True:
    query = input("Describe your medical concern: ")

    if query.lower() in ["exit", "quit"]:
        print("Stay healthy! Goodbye.")
        break

    # Handle bad input
    if len(query.split()) < 2:
        print("\nRecommendation: Please describe your symptoms clearly.\n")
        continue

    # -------------------------------
    # 6. Retrieval (BEST MATCH)
    # -------------------------------
    docs = db.similarity_search(query, k=1)

    if not docs:
        print("\nRecommendation: No suitable doctor found.\n")
        continue

    context = docs[0].page_content

    # -------------------------------
    # 7. Format Output (NO LLM CONFUSION)
    # -------------------------------
    result = format_doctor(context)

    print(f"\nRecommendation:\n{result}\n")
    print("-" * 40)