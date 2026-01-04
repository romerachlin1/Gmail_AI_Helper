import ollama
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
import base64
import redis
import json
import matplotlib.pyplot as plt
from collections import Counter

class GmailAIHelper:
    def __init__(self, i_model_name="phi3.5"):
        self.model_name = i_model_name
        self.client = ollama.Client()
        self.service = self.authenticate_gmail()
        
        self.redis_client = redis.Redis(
            host='localhost',
            port=6379,
            db=0,
            decode_responses=True
        )
        self.cache_expiry = 8 * 60 * 60

    def authenticate_gmail(self):
        flow = InstalledAppFlow.from_client_secrets_file('credentials.json', 
            ['https://www.googleapis.com/auth/gmail.readonly'])
        creds = flow.run_local_server(port=0)
        service = build('gmail', 'v1', credentials=creds)
        return service
    
    def get_from_cache(self, i_cache_key):
        try:
            cached_data = self.redis_client.get(i_cache_key)
            if cached_data:
                print(f"Cache HIT - Retrieved from Redis")
                return cached_data
            else:
                print(f"Cache MISS - Will call LLM")
                return None
        except redis.ConnectionError:
            print("Redis connection error - proceeding without cache")
            return None
    
    def save_to_cache(self, i_cache_key, i_response):
        try:
            self.redis_client.setex(
                i_cache_key,
                self.cache_expiry,
                i_response
            )
            print(f"Saved to Redis (expires in 8 hours)")
        except redis.ConnectionError:
            print("Redis connection error - could not cache response")
    
    def get_most_recent_emails(self, i_max_results=50):
        gmail_api_results = self.service.users().messages().list(userId='me', maxResults=i_max_results).execute()
        messages = gmail_api_results.get('messages', [])
        email_analysis_results = []

        for i, msg in enumerate(messages, 1):
            current_message = self.service.users().messages().get(userId='me', id=msg['id']).execute()
            headers = current_message['payload']['headers']
            sender = [h['value'] for h in headers if h['name'] == 'From'][0]
            subject = [h['value'] for h in headers if h['name'] == 'Subject'][0]
            
            try:
                if 'parts' in current_message['payload']:
                    body_data = current_message['payload']['parts'][0]['body']['data']
                else:
                    body_data = current_message['payload']['body']['data']
                
                body = base64.urlsafe_b64decode(body_data).decode('utf-8')
                body_preview = body[:100]
            except:
                body_preview = "[No body content]"
            
            email_categorized_in_json = self.process_email_with_cache(
                sender, subject, body_preview, msg['id']
            )
            
            try:
                analysis_from_json_to_dict = json.loads(email_categorized_in_json)
                email_analysis_results.append(analysis_from_json_to_dict)
            except json.JSONDecodeError:
                cleaned_result_from_llm_to_json = email_categorized_in_json.strip()
                if cleaned_result_from_llm_to_json.startswith('```json'):
                    cleaned_result_from_llm_to_json = cleaned_result_from_llm_to_json[7:]
                if cleaned_result_from_llm_to_json.endswith('```'):
                    cleaned_result_from_llm_to_json = cleaned_result_from_llm_to_json[:-3]
                try:
                    analysis_from_json_to_dict = json.loads(cleaned_result_from_llm_to_json.strip())
                    email_analysis_results.append(analysis_from_json_to_dict)
                except:
                    print(f"Could not parse JSON for email {i}")
                    email_analysis_results.append({
                        "category": "Other",
                        "priority": "Normal",
                        "requires_response": False
                    })
            
            print(f"\n{'='*60}")
            print(f"Email {i} Analysis")
            print(f"{'='*60}")
            print(f"From: {sender}")
            print(f"Subject: {subject}")
            print(f"\nAnalysis Result:")
            print(email_categorized_in_json)
            print(f"{'='*60}\n")
        
        self.show_visualizations(email_analysis_results)

    def process_email_with_cache(self, i_email_sender, i_email_subject, i_body_snippet, i_message_id):
        cache_key = f"email_analysis:{i_message_id}"        
        cached_response = self.get_from_cache(cache_key)
        
        if cached_response:
            return cached_response
        
        print(f"Calling LLM...")
        response = self.process_email(i_email_sender, i_email_subject, i_body_snippet)
        self.save_to_cache(cache_key, response)
        
        return response

    def process_email(self, i_email_sender, i_email_subject, i_body_snippet, i_stream=False):
        response = self.client.generate(
            model=self.model_name,
            prompt=f"""SYSTEM INSTRUCTION:
You are an expert Email Analyzer and Categorization Agent. Your sole task is to analyze the following email data and return a classification in the exact JSON format specified below. DO NOT output markdown code fences (like ```json), conversational text, explanations, or any characters outside of the raw JSON object. The response MUST start with the first curly brace {{ and end with the last curly brace }}.

INPUT DATA:

Email From: {i_email_sender}
Email Subject: {i_email_subject}
Body Snippet (First 100 chars): {i_body_snippet}

CATEGORIZATION CONSTRAINTS:

Category: Choose one: ["Work", "School", "Shopping", "Finance", "Social", "Spam", "Personal", "News/Subscription", "Other"]

Priority: Choose one: ["Urgent", "High", "Normal", "Low"]

Requires Response: Choose one: [True, False]

REQUIRED OUTPUT FORMAT:
(Return this exact structure, replacing values with your analysis):

{{
"category": "...",
"priority": "...",
"requires_response": true/false
}}""",
            stream=i_stream
        )
        return response['response']


    def show_visualizations(self, i_email_analysis_results):
        if not i_email_analysis_results:
            print("No results to visualize")
            return
        
        categories = [r.get('category', 'Other') for r in i_email_analysis_results]
        priorities = [r.get('priority', 'Normal') for r in i_email_analysis_results]
        responses_needed = [r.get('requires_response', False) for r in i_email_analysis_results]
        
        category_counts = Counter(categories)
        priority_counts = Counter(priorities)
        response_counts = Counter(responses_needed)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Email Analysis Dashboard', fontsize=16, fontweight='bold')
        
        ax1 = axes[0, 0]
        colors1 = plt.cm.Set3(range(len(category_counts)))
        ax1.pie(category_counts.values(), labels=category_counts.keys(), 
                autopct='%1.1f%%', startangle=90, colors=colors1)
        ax1.set_title('Email Categories', fontweight='bold')
        
        ax2 = axes[0, 1]
        priority_colors = {
            'Urgent': '#ff4444',
            'High': '#ff9944', 
            'Normal': '#44ff44',
            'Low': '#4444ff'
        }
        colors2 = [priority_colors.get(p, '#999999') for p in priority_counts.keys()]
        ax2.pie(priority_counts.values(), labels=priority_counts.keys(),
                autopct='%1.1f%%', startangle=90, colors=colors2)
        ax2.set_title('Email Priority', fontweight='bold')
        
        ax3 = axes[1, 0]
        response_labels = ['Response Needed' if k else 'No Response Needed' 
                          for k in response_counts.keys()]
        colors3 = ['#ff6b6b', '#51cf66']
        ax3.pie(response_counts.values(), labels=response_labels,
                autopct='%1.1f%%', startangle=90, colors=colors3)
        ax3.set_title('Response Required', fontweight='bold')
        
        ax4 = axes[1, 1]
        summary_data = {
            'Total Emails': len(i_email_analysis_results),
            'Need Response': sum(responses_needed),
            'Urgent': priority_counts.get('Urgent', 0),
            'High Priority': priority_counts.get('High', 0)
        }
        bars = ax4.bar(range(len(summary_data)), summary_data.values(), 
                      color=['#3498db', '#e74c3c', '#f39c12', '#9b59b6'])
        ax4.set_xticks(range(len(summary_data)))
        ax4.set_xticklabels(summary_data.keys(), rotation=45, ha='right')
        ax4.set_title('Summary Statistics', fontweight='bold')
        ax4.set_ylabel('Count')
        
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)
        print(f"Total Emails Analyzed: {len(i_email_analysis_results)}")
        print(f"\nCategory Breakdown:")
        for category, count in category_counts.most_common():
            percentage = (count / len(i_email_analysis_results)) * 100
            print(f"  {category}: {count} ({percentage:.1f}%)")
        print(f"\nPriority Breakdown:")
        for priority, count in priority_counts.most_common():
            percentage = (count / len(i_email_analysis_results)) * 100
            print(f"  {priority}: {count} ({percentage:.1f}%)")
        print(f"\nResponse Required: {sum(responses_needed)} emails ({(sum(responses_needed)/len(i_email_analysis_results)*100):.1f}%)")
        print("="*60)


def main():
    helper = GmailAIHelper()
    helper.get_most_recent_emails(i_max_results=50)

if __name__ == "__main__":
    main()