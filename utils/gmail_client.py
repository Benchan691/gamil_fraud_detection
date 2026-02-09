"""Gmail API integration helper."""

import os
import base64
import json
from typing import List, Dict, Optional
from email import message_from_string
from email.utils import parseaddr

try:
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import Flow, InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    GMAIL_AVAILABLE = True
except ImportError:
    GMAIL_AVAILABLE = False
    print("Warning: Gmail API libraries not installed. Install with: pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib")


class GmailClient:
    """Gmail API client for fetching and parsing emails."""
    
    SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
    
    def __init__(
        self,
        credentials_path: Optional[str] = None,
        token_path: Optional[str] = None
    ):
        """
        Initialize Gmail client.
        
        Args:
            credentials_path: Path to OAuth2 credentials JSON file
            token_path: Path to store/load token
        """
        if not GMAIL_AVAILABLE:
            raise ImportError(
                "Gmail API libraries not installed. "
                "Install with: pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib"
            )
        
        self.credentials_path = credentials_path or os.getenv('GMAIL_CREDENTIALS_PATH', 'credentials.json')
        self.token_path = token_path or os.getenv('GMAIL_TOKEN_PATH', 'token.json')
        self.service = None
        self.creds = None
    
    def authenticate(self) -> bool:
        """
        Authenticate with Gmail API.
        
        Returns:
            True if authentication successful
        """
        if not os.path.exists(self.credentials_path):
            raise FileNotFoundError(
                f"Credentials file not found at {self.credentials_path}. "
                "Please download OAuth2 credentials from Google Cloud Console."
            )
        
        # Load existing token
        if os.path.exists(self.token_path):
            self.creds = Credentials.from_authorized_user_file(self.token_path, self.SCOPES)
        
        # Refresh or get new token
        if not self.creds or not self.creds.valid:
            if self.creds and self.creds.expired and self.creds.refresh_token:
                self.creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_path, self.SCOPES
                )
                self.creds = flow.run_local_server(port=0)
            
            # Save token
            with open(self.token_path, 'w') as token:
                token.write(self.creds.to_json())
        
        # Build service
        try:
            self.service = build('gmail', 'v1', credentials=self.creds)
            return True
        except HttpError as error:
            print(f"An error occurred: {error}")
            return False
    
    def list_messages(
        self,
        query: str = '',
        max_results: int = 10,
        user_id: str = 'me'
    ) -> List[Dict]:
        """
        List messages from Gmail.
        
        Args:
            query: Gmail search query (e.g., 'is:unread', 'from:example@gmail.com')
            max_results: Maximum number of results
            user_id: User ID (use 'me' for authenticated user)
        
        Returns:
            List of message metadata dictionaries
        """
        if not self.service:
            raise ValueError("Not authenticated. Call authenticate() first.")
        
        try:
            results = self.service.users().messages().list(
                userId=user_id,
                q=query,
                maxResults=max_results
            ).execute()
            
            messages = results.get('messages', [])
            return messages
        except HttpError as error:
            print(f"An error occurred: {error}")
            return []
    
    def get_message(
        self,
        msg_id: str,
        user_id: str = 'me',
        format: str = 'full'
    ) -> Optional[Dict]:
        """
        Get a specific message.
        
        Args:
            msg_id: Message ID
            user_id: User ID (use 'me' for authenticated user)
            format: Message format ('full', 'metadata', 'minimal', 'raw')
        
        Returns:
            Message dictionary or None
        """
        if not self.service:
            raise ValueError("Not authenticated. Call authenticate() first.")
        
        try:
            message = self.service.users().messages().get(
                userId=user_id,
                id=msg_id,
                format=format
            ).execute()
            
            return message
        except HttpError as error:
            print(f"An error occurred: {error}")
            return None
    
    def parse_message(self, message: Dict) -> Dict:
        """
        Parse Gmail message into structured format.
        
        Args:
            message: Gmail message dictionary
        
        Returns:
            Parsed email dictionary with subject, body, headers
        """
        payload = message.get('payload', {})
        headers = payload.get('headers', [])
        
        # Extract headers
        header_dict = {}
        for header in headers:
            name = header.get('name', '').lower()
            value = header.get('value', '')
            header_dict[name] = value
        
        # Get subject and from
        subject = header_dict.get('subject', '')
        from_header = header_dict.get('from', '')
        from_name, from_email = parseaddr(from_header)
        
        # Extract body
        body = self._extract_body(payload)
        
        # Parse other headers
        parsed_headers = {
            'from': from_email,
            'from_name': from_name,
            'reply-to': header_dict.get('reply-to', ''),
            'cc': header_dict.get('cc', ''),
            'bcc': header_dict.get('bcc', ''),
            'date': header_dict.get('date', ''),
            'to': header_dict.get('to', '')
        }
        
        return {
            'id': message.get('id', ''),
            'thread_id': message.get('threadId', ''),
            'subject': subject,
            'body': body,
            'headers': parsed_headers,
            'snippet': message.get('snippet', ''),
            'timestamp': message.get('internalDate', '')
        }
    
    def _extract_body(self, payload: Dict) -> str:
        """Extract email body from payload."""
        body = ""
        
        # Check if multipart
        if 'parts' in payload:
            for part in payload['parts']:
                mime_type = part.get('mimeType', '')
                body_data = part.get('body', {}).get('data', '')
                
                if mime_type == 'text/plain':
                    if body_data:
                        body += base64.urlsafe_b64decode(body_data).decode('utf-8', errors='ignore')
                elif mime_type == 'text/html' and not body:
                    # Use HTML if plain text not available
                    if body_data:
                        body += base64.urlsafe_b64decode(body_data).decode('utf-8', errors='ignore')
        else:
            # Single part message
            mime_type = payload.get('mimeType', '')
            body_data = payload.get('body', {}).get('data', '')
            
            if body_data:
                if mime_type == 'text/plain' or mime_type == 'text/html':
                    body = base64.urlsafe_b64decode(body_data).decode('utf-8', errors='ignore')
        
        return body
    
    def fetch_emails(
        self,
        query: str = '',
        max_results: int = 10
    ) -> List[Dict]:
        """
        Fetch and parse emails from Gmail.
        
        Args:
            query: Gmail search query
            max_results: Maximum number of emails to fetch
        
        Returns:
            List of parsed email dictionaries
        """
        messages = self.list_messages(query, max_results)
        parsed_emails = []
        
        for msg in messages:
            msg_id = msg.get('id', '')
            full_message = self.get_message(msg_id)
            
            if full_message:
                parsed = self.parse_message(full_message)
                parsed_emails.append(parsed)
        
        return parsed_emails


def example_usage():
    """Example usage of Gmail client."""
    if not GMAIL_AVAILABLE:
        print("Gmail API libraries not available")
        return
    
    # Initialize client
    client = GmailClient()
    
    # Authenticate
    if client.authenticate():
        print("Authentication successful!")
        
        # Fetch unread emails
        emails = client.fetch_emails(query='is:unread', max_results=5)
        
        print(f"\nFetched {len(emails)} emails:")
        for email in emails:
            print(f"\nSubject: {email['subject']}")
            print(f"From: {email['headers']['from']}")
            print(f"Snippet: {email['snippet'][:100]}...")
    else:
        print("Authentication failed")


if __name__ == "__main__":
    example_usage()
