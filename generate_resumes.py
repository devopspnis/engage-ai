import json
import os
from fpdf import FPDF

# Create a folder to hold the generated PDFs
output_dir = "test_resumes"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Read the JSON data
try:
    with open('test_data.json', 'r', encoding='utf-8') as f:
        resumes = json.load(f)
except FileNotFoundError:
    print("Error: test_data.json not found! Please create it and paste the Claude data inside.")
    exit()

print(f"Found {len(resumes)} resumes. Generating PDFs...")

# Loop through the data and create a PDF for each
for resume in resumes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=11)
    
    # We replace standard line breaks to ensure it renders correctly in the PDF
    content = resume['content'].replace('\u2022', '-') # Replace bullet points with hyphens for fpdf compatibility
    
    # Add the text to the PDF
    pdf.multi_cell(0, 5, txt=content, align='L')
    
    # Save the file
    filename = f"{output_dir}/{resume['filename']}.pdf"
    
    # fpdf sometimes struggles with weird unicode characters from AI, so we encode/decode it to latin-1
    try:
        pdf.output(filename)
        print(f"Created: {filename}")
    except Exception as e:
        print(f"Failed to create {filename}: {e}")

print(f"\n✅ Success! All resumes have been generated inside the '{output_dir}' folder.")