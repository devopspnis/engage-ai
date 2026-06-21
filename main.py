from fastapi import FastAPI, UploadFile, File
from typing import List
import pdfplumber
import io
import re 
from fastapi.middleware.cors import CORSMiddleware
import os
import json 
from dotenv import load_dotenv

# --- Import the modern GenAI SDK and Pydantic ---
from groq import Groq 
from pydantic import BaseModel, Field
from supabase import create_client, Client
import boto3 
import uuid 

# --- Initialize Web Server ---
app = FastAPI(title="Talent Pool API")

# --- Configure CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LOAD ENVIRONMENT VARIABLES ---
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("\n⚠️ WARNING: GROQ_API_KEY not found! Please check your .env file. ⚠️\n")
else:
    print("\n✅ API Key loaded successfully!\n")

# --- SUPABASE CONFIGURATION ---
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

# Initialize Supabase client globally
supabase: Client | None = None
if not supabase_url or not supabase_key:
    print("\n⚠️ WARNING: Supabase credentials not found in .env! Database saving will be skipped. ⚠️\n")
else:
    supabase = create_client(supabase_url, supabase_key)
    print("\n✅ Supabase connected successfully!\n")

# --- AWS S3 CONFIGURATION ---
aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
aws_region = os.getenv("AWS_REGION")
aws_bucket_name = os.getenv("AWS_BUCKET_NAME")

s3_client = None
if aws_access_key and aws_secret_key and aws_bucket_name:
    try:
        s3_client = boto3.client(
            's3',
            aws_access_key_id=aws_access_key,
            aws_secret_access_key=aws_secret_key,
            region_name=aws_region
        )
        print("\n✅ AWS S3 connected successfully!\n")
    except Exception as e:
        print(f"\n⚠️ WARNING: Failed to connect to AWS S3: {e} ⚠️\n")
else:
    print("\n⚠️ WARNING: AWS credentials missing in .env! S3 upload will be skipped. ⚠️\n")

# Initialize the Groq AI client
client = Groq(api_key=api_key) if api_key else None

# --- DEFINE THE AI SCHEMA ---
class AIProfileExtraction(BaseModel):
    skills: List[str] = Field(description="List of professional skills extracted from the resume.")
    total_years_experience: int = Field(description="Total cumulative years of professional experience. Default to 0 if unknown.")
    most_recent_job_title: str = Field(description="The most recent or current job title of the candidate.")
    location: str = Field(description="The city and state/country of the candidate. Default to 'Unknown' if not found.")


# --- ENDPOINTS ---

@app.get("/")
async def root():
    return {"message": "Server is running! Go to http://127.0.0.1:8000/docs to test the API."}


@app.post("/upload")
async def upload_resumes(files: List[UploadFile] = File(...)):
    """
    Accepts multiple uploaded files, reads PDF text, scrubs PII, 
    uses Gemini AI to extract structured data, and saves to Supabase.
    """
    processed_resumes = []
    
    for file in files:
        content = await file.read()
        extracted_text = ""

        # 1. Read PDF
        if file.filename.lower().endswith(".pdf"):
            try:
                with pdfplumber.open(io.BytesIO(content)) as pdf:
                    for page in pdf.pages:
                        text = page.extract_text()
                        if text:
                            extracted_text += text + "\n"
            except Exception as e:
                extracted_text = f"Error reading PDF: {str(e)}"
        else:
            extracted_text = "Skipped: Currently only supporting .pdf files."

        # 2. Extract & Scrub PII
        email_regex = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
        phone_regex = r'(?:\+\d{1,3}[-.\s]?)?\(?\d{2,5}\)?[-.\s]?\d{3,5}[-.\s]?\d{3,5}'
        linkedin_regex = r'(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?'
        github_regex = r'(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+/?'
        
        emails = re.findall(email_regex, extracted_text)
        phones = re.findall(phone_regex, extracted_text)
        linkedins = re.findall(linkedin_regex, extracted_text)
        githubs = re.findall(github_regex, extracted_text)

        lines = [line.strip() for line in extracted_text.split('\n') if line.strip()]
        candidate_name = lines[0] if lines else "Unknown"

        scrubbed_text = extracted_text
        scrubbed_text = re.sub(email_regex, '[EMAIL]', scrubbed_text)
        scrubbed_text = re.sub(phone_regex, '[PHONE]', scrubbed_text)
        scrubbed_text = re.sub(linkedin_regex, '[LINKEDIN]', scrubbed_text)
        scrubbed_text = re.sub(github_regex, '[GITHUB]', scrubbed_text)

        # --- AWS S3 UPLOAD ---
        s3_url = None
        s3_status = "Not configured"
        if s3_client and aws_bucket_name:
            try:
                # Generate a unique filename to prevent overwriting
                unique_filename = f"{uuid.uuid4()}_{file.filename}"
                
                # Upload the raw content (bytes) to S3
                s3_client.upload_fileobj(
                    io.BytesIO(content), 
                    aws_bucket_name, 
                    unique_filename,
                    ExtraArgs={'ContentType': 'application/pdf', 'ContentDisposition': 'inline'}
                )
                
                # Construct the public URL
                s3_url = f"https://{aws_bucket_name}.s3.{aws_region}.amazonaws.com/{unique_filename}"
                s3_status = "Success"
            except Exception as e:
                s3_status = f"Failed: {str(e)}"
                print(f"S3 Upload Error: {e}")
        else:
            s3_status = "Skipped (Missing credentials or bucket name in .env)"

        # 3. AI Extraction
        ai_data = None
        if not api_key or not client:
            ai_data = {"error": "API Key not configured."}
        else:
            try:
                prompt = f"""
                You are an expert technical recruiter. Analyze the following scrubbed resume text and extract the candidate's core skills, total years of experience, most recent job title, and location.
                
                Resume Text:
                {scrubbed_text}
                """
                
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile", 
                    messages=[
                        {
                            "role": "system",
                            "content": f"You are a helpful assistant that strictly outputs JSON. The JSON object must match this schema: {AIProfileExtraction.model_json_schema()}"
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    response_format={"type": "json_object"}
                )
                
                ai_data_str = response.choices[0].message.content
                ai_data = json.loads(ai_data_str)
            except Exception as e:
                ai_data = {"error": f"AI extraction failed: {str(e)}"}

        # 4. Save to Database
        if supabase and ai_data and "error" not in ai_data:
            try:
                # Insert raw candidate record
                raw_insert = supabase.table("raw_candidates").insert({
                    "filename": file.filename,
                    "s3_url": s3_url # <-- Save the S3 link!
                }).execute()
                
                candidate_id = raw_insert.data[0]['id']

                # Insert extracted profile
                supabase.table("extracted_profiles").insert({
                    "candidate_id": candidate_id,
                    "name": candidate_name,
                    "email": emails[0] if emails else None,
                    "phone": phones[0] if phones else None,
                    "linkedin_url": linkedins[0] if linkedins else None,
                    "total_years_experience": ai_data.get("total_years_experience", 0),
                    "most_recent_job_title": ai_data.get("most_recent_job_title", "Unknown"),
                    "location": ai_data.get("location", "Unknown"),
                    "skills": ai_data.get("skills", [])
                }).execute()
                
                ai_data["database_status"] = "Saved to Supabase!"
            except Exception as e:
                print(f"Database error: {e}")
                ai_data["database_status"] = f"Failed to save: {str(e)}"

        # 5. Append to Response
        processed_resumes.append({
            "filename": file.filename,
            "s3_status": s3_status,
            "s3_url": s3_url,
            "extracted_pii": {
                "name": candidate_name,
                "email": emails[0] if emails else None,
                "phone": phones[0] if phones else None,
                "linkedin": linkedins[0] if linkedins else None,
                "github": githubs[0] if githubs else None
            },
            "ai_analysis": ai_data,
            "scrubbed_text": scrubbed_text 
        })

    return {
        "message": f"Successfully processed {len(files)} file(s).",
        "data": processed_resumes
    }


@app.get("/candidates")
async def get_candidates(skill: str = None, min_experience: int = 0, location: str = None):
    """
    Fetches candidates from Supabase and applies filters if provided.
    """
    if not supabase:
        return {"error": "Database not connected."}
        
    try:
        query = supabase.table("extracted_profiles").select("*")
        
        # Filter by Minimum Experience
        if min_experience > 0:
            query = query.gte("total_years_experience", min_experience)
            
        # Filter by Location
        if location:
            query = query.ilike("location", f"%{location}%")
            
        response = query.execute()
        candidates = response.data

        # Filter by Skill (Python-side)
        if skill:
            skill_lower = skill.lower()
            filtered_candidates = [
                c for c in candidates 
                if any(skill_lower in s.lower() for s in c.get("skills", []))
            ]
            candidates = filtered_candidates

        return {"data": candidates}
        
    except Exception as e:
        return {"error": f"Failed to fetch candidates: {str(e)}"}

# --- PAGE 2 DELETE ENDPOINT ---
@app.delete("/candidates/{candidate_id}")
async def delete_candidate(candidate_id: str):
    """
    Deletes a candidate completely from the Supabase database.
    Due to ON DELETE CASCADE in the schema, deleting from raw_candidates 
    automatically deletes their profile from extracted_profiles.
    """
    if not supabase:
        return {"error": "Database not connected."}
        
    try:
        # Delete from the parent table
        response = supabase.table("raw_candidates").delete().eq("id", candidate_id).execute()
        
        return {"message": "Candidate deleted successfully!"}
    except Exception as e:
        return {"error": f"Failed to delete candidate: {str(e)}"}