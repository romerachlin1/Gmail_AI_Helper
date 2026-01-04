from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

flow = InstalledAppFlow.from_client_secrets_file('credentials.json', 
    ['https://www.googleapis.com/auth/gmail.readonly'])
creds = flow.run_local_server(port=0)
service = build('gmail', 'v1', credentials=creds)

results = service.users().messages().list(userId='me', maxResults=1).execute()
msg_id = results['messages'][0]['id']

message = service.users().messages().get(userId='me', id=msg_id).execute()
headers = message['payload']['headers']

sender = [h['value'] for h in headers if h['name'] == 'From'][0]
subject = [h['value'] for h in headers if h['name'] == 'Subject'][0]

print(f'From: {sender}')
print(f'Subject: {subject}')