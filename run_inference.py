import pandas as pd
from problem1_a import build_or_load_vectorstore, rag_chat  # import your FAISS RAG code

CSV_PATH = "baselines.csv"
OUTPUT_PATH = "rag_inference_results.csv"
FAISS_DIR = "./faiss_rag"  # FAISS vectorstore folder
OUTPUT_TXT_PATH = "rag_inference_results.txt"

def save_to_txt(results, file_path):
    """Save results to a formatted text file"""
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("RAG INFERENCE RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        for i, result in enumerate(results, 1):
            f.write(f"ENTRY {i}\n")
            f.write("-" * 40 + "\n")
            f.write(f"Turn Type: {result['turn_type']}\n")
            f.write(f"Question: {result['question']}\n")
            f.write(f"Answer: {result['answer1']}\n")
            
            # If it's a multi-turn conversation with follow-ups
            if result['turn_type'] == 'multi':
                if 'follow_up' in result and result.get('follow_up'):
                    f.write(f"\nFollow-up Question 1: {result['follow_up']}\n")
                    f.write(f"Follow-up Answer 1: {result.get('answer2', '')}\n")
                
                if 'follow_up2' in result and result.get('follow_up2'):
                    f.write(f"\nFollow-up Question 2: {result['follow_up2']}\n")
                    f.write(f"Follow-up Answer 2: {result.get('answer3', '')}\n")
                    
                if 'follow_up3' in result and result.get('follow_up3'):
                    f.write(f"\nFollow-up Question 3: {result['follow_up3']}\n")
                    f.write(f"Follow-up Answer 3: {result.get('answer4', '')}\n")
            
            f.write("\n" + "=" * 80 + "\n\n")
            
def main():
    # Load CSV
    df = pd.read_csv(CSV_PATH)

    # Load FAISS vectorstore once
    vs = build_or_load_vectorstore(FAISS_DIR)

    results = []

    for idx, row in df.iterrows():
        session_id = f"row_{idx}"  # each row gets its own session

        question = str(row["question"]).strip()
        follow_up = str(row.get("follow_up", "")).strip()
        follow_up2 = str(row.get("follow_up2", "")).strip()
        follow_up3 = str(row.get("follow_up3", "")).strip()
        turn_type = str(row["turn_type"]).strip().lower()

        if not question:
            continue

        # --- first turn ---
        ans1 = rag_chat(question, session_id, vs)

        result_entry = {
            "turn_type": turn_type,
            "question": question,
            "answer1": ans1
        }

        if turn_type == "multi":
            # --- follow-up turn 1 in same session ---
            if follow_up:
                ans2 = rag_chat(follow_up, session_id, vs)
                result_entry["follow_up"] = follow_up
                result_entry["answer2"] = ans2
            
            # --- follow-up turn 2 in same session ---
            if follow_up2:
                ans3 = rag_chat(follow_up2, session_id, vs)
                result_entry["follow_up2"] = follow_up2
                result_entry["answer3"] = ans3
                
            # --- follow-up turn 3 in same session ---
            if follow_up3:
                ans4 = rag_chat(follow_up3, session_id, vs)
                result_entry["follow_up3"] = follow_up3
                result_entry["answer4"] = ans4

        results.append(result_entry)

    # Save results
    out_df = pd.DataFrame(results)
    out_df.to_csv(OUTPUT_PATH, index=False)
    print(f"✅ Inference done. Results saved to {OUTPUT_PATH}")

    # Save results to TXT
    save_to_txt(results, OUTPUT_TXT_PATH)
    print(f"✅ TXT saved to {OUTPUT_TXT_PATH}")
    print(f"✅ Inference done. Processed {len(results)} entries.")

if __name__ == "__main__":
    main()