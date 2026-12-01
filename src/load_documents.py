from pathlib import Path

# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Locate the company policy document
file_path = BASE_DIR / "data" / "company_policies.txt"

# Read the document
with open(file_path, "r", encoding="utf-8") as file:
    policy_data = file.read()

# Display the document
print("Company Policy Document Loaded Successfully!")
print("---------------------------------------------")
print(policy_data)

# Display total characters
print("---------------------------------------------")
print("Total Characters:", len(policy_data))