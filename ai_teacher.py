#!/usr/bin/env python3
"""
AI Teacher - Dynamic Dialogue System

The AI generates dialogue options on-the-fly and maintains conversation history
for back/forward navigation.
"""

import os
import sys
import json
from dotenv import load_dotenv
from dataclasses import dataclass, asdict
from typing import List, Optional
from openai import OpenAI

# Load environment variables
load_dotenv()


# Configuration
class Config:
    """Application configuration."""
    def __init__(self):
        self.nebius_api_key = os.getenv("NEBIUS_API_KEY")
        self.nebius_base_url = os.getenv("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")
        self.nebius_model = os.getenv("NEBIUS_MODEL", "meta-llama/Llama-3.3-70B-Instruct-fast")
        self.nebius_timeout = float(os.getenv("NEBIUS_TIMEOUT", "30.0"))
        self.nebius_max_retries = int(os.getenv("NEBIUS_MAX_RETRIES", "1"))
        self.ai_context_window_size = int(os.getenv("AI_CONTEXT_WINDOW_SIZE", "20"))
        self.ai_temperature = float(os.getenv("AI_TEMPERATURE", "0.7"))
        
        if not self.nebius_api_key:
            raise ValueError("NEBIUS_API_KEY not found in environment variables")


# AI Client
class NebiusAIClient:
    """Client for Nebius AI API using OpenAI SDK."""
    
    def __init__(self, api_key: str, base_url: str, model: str, timeout: float, 
                 max_retries: int, context_window_size: int, temperature: float):
        self.model = model
        self.temperature = temperature
        self.context_window_size = context_window_size
        
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries
        )


@dataclass
class DialogueNode:
    """A node in the dynamically generated dialogue tree."""
    id: int
    teacher_message: str
    choices: List[str]
    parent_id: Optional[int] = None


class DynamicDialogueTree:
    """Manages a dynamically generated dialogue tree."""
    
    def __init__(self):
        self.nodes = {}
        self.current_node_id = 0
        self.next_id = 1
        self.history = [0]  # Stack of visited node IDs
    
    def add_node(self, teacher_message: str, choices: List[str], parent_id: Optional[int] = None) -> int:
        """Add a new node to the tree."""
        node_id = self.next_id
        self.next_id += 1
        
        node = DialogueNode(
            id=node_id,
            teacher_message=teacher_message,
            choices=choices,
            parent_id=parent_id
        )
        
        self.nodes[node_id] = node
        return node_id
    
    def get_current_node(self) -> Optional[DialogueNode]:
        """Get the current node."""
        return self.nodes.get(self.current_node_id)
    
    def navigate_to(self, node_id: int):
        """Navigate to a specific node."""
        if node_id in self.nodes:
            self.current_node_id = node_id
            self.history.append(node_id)
    
    def go_back(self) -> bool:
        """Go back to the previous node."""
        if len(self.history) > 1:
            self.history.pop()  # Remove current
            self.current_node_id = self.history[-1]
            return True
        return False
    
    def save_to_file(self, filename: str):
        """Save the dialogue tree to a JSON file."""
        data = {
            'nodes': {str(k): asdict(v) for k, v in self.nodes.items()},
            'current_node_id': self.current_node_id,
            'next_id': self.next_id,
            'history': self.history
        }
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load_from_file(cls, filename: str) -> 'DynamicDialogueTree':
        """Load a dialogue tree from a JSON file."""
        with open(filename, 'r') as f:
            data = json.load(f)
        
        tree = cls()
        tree.current_node_id = data['current_node_id']
        tree.next_id = data.get('next_id', len(data['nodes']) + 1)
        tree.history = data['history']
        
        # Reconstruct nodes
        for node_id_str, node_data in data['nodes'].items():
            node_id = int(node_id_str)
            tree.nodes[node_id] = DialogueNode(**node_data)
        
        return tree


def repair_incomplete_json(content: str) -> str:
    """
    Attempt to repair incomplete JSON by adding missing closing brackets.
    
    This handles cases where the AI response was truncated mid-generation,
    leaving unclosed arrays or objects.
    
    Args:
        content: Potentially incomplete JSON string
        
    Returns:
        Repaired JSON string with balanced brackets
        
    Example:
        Input:  '{"message": "Hello", "choices": ["opt1", "opt2"'
        Output: '{"message": "Hello", "choices": ["opt1", "opt2"]}'
    """
    if content.endswith("}"):
        return content
    
    # Count opening and closing brackets
    open_braces = content.count("{")
    close_braces = content.count("}")
    open_brackets = content.count("[")
    close_brackets = content.count("]")
    
    # Add missing closing brackets/braces
    if open_brackets > close_brackets:
        content += "]" * (open_brackets - close_brackets)
    if open_braces > close_braces:
        content += "}" * (open_braces - close_braces)
    
    return content


def extract_json_from_response(content: str) -> str:
    """
    Extract JSON from AI response that may be wrapped in markdown code blocks.
    
    Some AI models wrap JSON in ```json or ``` blocks. This function
    extracts the actual JSON content.
    
    Args:
        content: Raw AI response
        
    Returns:
        Extracted JSON string
        
    Example:
        Input:  '```json\n{"key": "value"}\n```'
        Output: '{"key": "value"}'
    """
    content = content.strip()
    
    # Extract JSON if wrapped in markdown
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()
    
    return content


def list_saved_conversations() -> List[tuple[str, str]]:
    """
    List all saved conversations.
    
    Returns:
        List of (filename, topic_name) tuples
    """
    history_dir = "dialogue_history"
    if not os.path.exists(history_dir):
        return []
    
    conversations = []
    for filename in os.listdir(history_dir):
        if filename.startswith("dialogue_history_") and filename.endswith(".json"):
            # Extract topic name from filename
            topic_name = filename.replace("dialogue_history_", "").replace(".json", "").replace("_", " ").title()
            conversations.append((os.path.join(history_dir, filename), topic_name))
    
    return sorted(conversations, key=lambda x: x[1])


def select_conversation_mode() -> tuple[str, Optional[str]]:
    """
    Let user choose between new conversation or continuing an existing one.
    
    Returns:
        (mode, filepath) where mode is 'new' or 'continue', filepath is None for new
    """
    saved_conversations = list_saved_conversations()
    
    print("=" * 60)
    print("CONVERSATION MODE")
    print("=" * 60)
    print()
    
    if not saved_conversations:
        print("No saved conversations found. Starting a new conversation.")
        print()
        return ('new', None)
    
    print("What would you like to do?")
    print()
    print("  1. Start a new conversation")
    print("  2. Continue a previous conversation")
    print()
    
    choice = input("Your choice: ").strip()
    print()
    
    if choice == "2":
        print("=" * 60)
        print("SAVED CONVERSATIONS")
        print("=" * 60)
        print()
        
        for i, (filepath, topic_name) in enumerate(saved_conversations, 1):
            print(f"  {i}. {topic_name}")
        print()
        
        conv_choice = input("Select conversation (number): ").strip()
        print()
        
        try:
            conv_idx = int(conv_choice) - 1
            if 0 <= conv_idx < len(saved_conversations):
                return ('continue', saved_conversations[conv_idx][0])
            else:
                print("Invalid choice. Starting new conversation.")
                print()
                return ('new', None)
        except ValueError:
            print("Invalid input. Starting new conversation.")
            print()
            return ('new', None)
    
    return ('new', None)


def select_response_length() -> tuple[str, int]:
    """
    Let user choose response length preference.
    
    Returns:
        (description, max_sentences) tuple
    """
    print("=" * 60)
    print("RESPONSE LENGTH")
    print("=" * 60)
    print()
    print("How detailed should the teacher's responses be?")
    print()
    print("  1. Short (2-3 sentences) - Quick, concise explanations")
    print("  2. Medium (4-6 sentences) - Balanced detail and brevity")
    print("  3. Deep Dive (7-10 sentences) - Comprehensive explanations")
    print()
    
    choice = input("Your choice (default: 1): ").strip()
    print()
    
    if choice == "2":
        return ("4-6 sentences", 6)
    elif choice == "3":
        return ("7-10 sentences", 10)
    else:
        return ("2-3 sentences", 3)


def generate_dialogue_response(ai_client: NebiusAIClient, topic: str, context: str = "", max_sentences: int = 3) -> tuple[str, List[str]]:
    """
    Generate a short teacher response and dialogue choices.
    
    Returns:
        (teacher_message, list_of_choices)
    """
    
    if context:
        # When there's context, make the AI respond to what the student chose
        system_prompt = f"""You are an AI teacher teaching about {topic}.

{context}

Now respond to what the student chose. RESPOND WITH VALID JSON ONLY:
{{
  "message": "{max_sentences} sentence response directly addressing their choice",
  "choices": ["option 1", "option 2", "option 3", "option 4"]
}}

Rules:
- Message: {max_sentences} sentences max, directly answer what they chose
- Choices: Mix of options:
  * 2-3 choices should let students dive deeper into specific things you just mentioned
  * 1-2 choices should explore related new topics
  * Example: If you mention "Blackbeard, Calico Jack, and Anne Bonny", offer choices like "Tell me more about Blackbeard" or "Learn about Anne Bonny's story"
- DO NOT repeat previous content"""
        
        user_message = "Continue the lesson based on the student's choice"
    else:
        # Initial greeting for the topic
        system_prompt = f"""You are an AI teacher. Introduce {topic} briefly.

RESPOND WITH VALID JSON ONLY:
{{
  "message": "{max_sentences} sentence introduction to {topic}",
  "choices": ["option 1", "option 2", "option 3", "option 4"]
}}

Rules:
- Message: {max_sentences} sentences introducing the topic
- Choices: 4 different aspects to explore"""
        
        user_message = f"Introduce {topic}"
    
    # Try up to 2 times
    for attempt in range(2):
        try:
            response = ai_client._client.chat.completions.create(
                model=ai_client.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.7,
                max_tokens=800  # Increased significantly
            )
            
            # Get response content
            content = response.choices[0].message.content
            
            if not content or content.strip() == "":
                raise ValueError("Empty response from AI")
            
            # Extract JSON from markdown if needed
            content = extract_json_from_response(content)
            
            # Try to fix incomplete JSON
            content = repair_incomplete_json(content)
            
            # Parse JSON
            data = json.loads(content)
            
            # Validate structure
            if "message" not in data or "choices" not in data:
                raise ValueError("Missing required fields")
            
            if not isinstance(data["choices"], list):
                raise ValueError("Choices must be a list")
            
            # Ensure exactly 4 choices
            choices = data["choices"][:4]
            while len(choices) < 4:
                choices.append(f"Tell me more about {topic}")
            
            return data["message"], choices
            
        except json.JSONDecodeError as e:
            if attempt == 0:
                print(f"JSON parse error (attempt {attempt + 1}), retrying...")
                continue
            else:
                print(f"Error parsing AI response: {e}")
                if 'content' in locals() and content:
                    print(f"Raw response: {content[:500]}")
        except Exception as e:
            if attempt == 0:
                print(f"Error (attempt {attempt + 1}): {e}, retrying...")
                continue
            else:
                print(f"Error generating response: {e}")
    
    # Fallback after all retries
    return (
        f"Let me tell you about {topic}! It's a fascinating subject with many interesting aspects.",
        [
            "Tell me more about the basics",
            "Can you explain with an example?",
            "What's the most important thing to know?",
            "How does this relate to everyday life?"
        ]
    )


def main():
    """Main interactive dialogue flow."""
    
    print("=" * 60)
    print("AI TEACHER - DYNAMIC DIALOGUE")
    print("=" * 60)
    print()
    
    # Load configuration
    try:
        config = Config()
    except ValueError as e:
        print(f"Configuration error: {e}")
        return 1
    
    # Initialize AI client
    print("Initializing AI Teacher...")
    ai_client = NebiusAIClient(
        api_key=config.nebius_api_key,
        base_url=config.nebius_base_url,
        model=config.nebius_model,
        timeout=config.nebius_timeout,
        max_retries=config.nebius_max_retries,
        context_window_size=config.ai_context_window_size,
        temperature=config.ai_temperature
    )
    print("✓ Ready!")
    print()
    
    # Select conversation mode
    mode, filepath = select_conversation_mode()
    
    # Select response length for new conversations
    if mode == 'new':
        response_desc, max_sentences = select_response_length()
    else:
        # For continued conversations, use default
        response_desc, max_sentences = ("2-3 sentences", 3)
    
    if mode == 'continue' and filepath:
        # Load existing conversation
        try:
            dialogue_tree = DynamicDialogueTree.load_from_file(filepath)
            
            # Extract topic from filename
            topic = os.path.basename(filepath).replace("dialogue_history_", "").replace(".json", "").replace("_", " ")
            
            print("=" * 60)
            print(f"CONTINUING LESSON: {topic.title()}")
            print("=" * 60)
            print()
            print(f"✓ Loaded conversation with {len(dialogue_tree.nodes)} nodes")
            print()
            
        except Exception as e:
            print(f"Error loading conversation: {e}")
            print("Starting a new conversation instead.")
            print()
            mode = 'new'
    
    if mode == 'new':
        # AI Greeting
        greeting_prompt = """You are a friendly AI teacher. Greet the student warmly and ask what they want to learn about. Keep it brief (2-3 sentences)."""
        
        try:
            greeting = ai_client._client.chat.completions.create(
                model=ai_client.model,
                messages=[
                    {"role": "system", "content": greeting_prompt},
                    {"role": "user", "content": "Hello!"}
                ],
                temperature=0.8,
                max_tokens=150
            )
            
            greeting_text = greeting.choices[0].message.content
            if greeting_text and greeting_text.strip():
                print(f"[Teacher]: {greeting_text}")
            else:
                print("[Teacher]: Hello! I'm your AI teacher. What would you like to learn about today?")
            print()
            
        except Exception as e:
            print(f"[Teacher]: Hello! I'm your AI teacher. What would you like to learn about today?")
            print()
        
        # Get topic from student
        print("What would you like to learn about?")
        topic = input("You: ").strip()
        
        if not topic or topic.lower() in ['exit', 'quit']:
            print("\n[Teacher]: Goodbye!")
            return 0
        
        print()
        print("=" * 60)
        print(f"LESSON: {topic}")
        print(f"Response Length: {response_desc}")
        print("=" * 60)
        print()
        
        # Initialize dialogue tree
        dialogue_tree = DynamicDialogueTree()
        
        # Generate initial response
        teacher_msg, choices = generate_dialogue_response(ai_client, topic, "", max_sentences)
        
        # Add root node
        root_id = 0
        dialogue_tree.nodes[root_id] = DialogueNode(
            id=root_id,
            teacher_message=teacher_msg,
            choices=choices,
            parent_id=None
        )
        dialogue_tree.current_node_id = root_id
    
    # Main dialogue loop
    while True:
        current_node = dialogue_tree.get_current_node()
        
        if not current_node:
            print("Error: Lost track of conversation")
            break
        
        # Show teacher message
        print(f"[Teacher]: {current_node.teacher_message}")
        print()
        
        # Show choices
        print("What would you like to explore?")
        print()
        for i, choice in enumerate(current_node.choices, 1):
            print(f"  {i}. {choice}")
        print(f"  5. Ask your own question")
        
        # Add navigation options
        if len(dialogue_tree.history) > 1:
            print(f"  B. Go back")
        print(f"  X. Exit lesson")
        print()
        
        # Get user choice
        user_input = input("Your choice: ").strip().upper()
        
        if user_input == 'X':
            print("\n[Teacher]: Great job today! Keep learning!")
            break
        
        elif user_input == 'B' and len(dialogue_tree.history) > 1:
            dialogue_tree.go_back()
            print()
            continue
        
        elif user_input == '5':
            # Free question mode
            print()
            question = input("Your question: ").strip()
            
            if not question:
                print("No question entered.")
                print()
                continue
            
            # Generate answer to free question
            answer_prompt = f"""You are teaching about {topic}. The student asked: "{question}"

Answer in 2-3 sentences. Be clear and educational."""
            
            try:
                answer_response = ai_client._client.chat.completions.create(
                    model=ai_client.model,
                    messages=[
                        {"role": "system", "content": answer_prompt},
                        {"role": "user", "content": question}
                    ],
                    temperature=0.7,
                    max_tokens=200
                )
                
                answer = answer_response.choices[0].message.content
                
                if answer and answer.strip():
                    print()
                    print(f"[Teacher]: {answer}")
                    print()
                else:
                    print()
                    print(f"[Teacher]: That's an interesting question about {topic}. Let me think about that...")
                    print()
                
                # Ask if they want to continue from here or go back
                print("Would you like to:")
                print("  1. Continue exploring from here")
                print("  2. Go back to previous choices")
                print()
                
                continue_choice = input("Your choice: ").strip()
                
                if continue_choice == "1":
                    # Generate new dialogue options based on the Q&A
                    context = f"""The student asked: "{question}"
You answered: {answer}

Now continue the lesson from here, building on this Q&A."""
                    new_msg, new_choices = generate_dialogue_response(ai_client, topic, context, max_sentences)
                    
                    # Add new node
                    new_node_id = dialogue_tree.add_node(
                        teacher_message=new_msg,
                        choices=new_choices,
                        parent_id=current_node.id
                    )
                    
                    dialogue_tree.navigate_to(new_node_id)
                    print()
                else:
                    # Stay at current node
                    print()
                    
            except Exception as e:
                print(f"Error processing question: {e}")
                print()
        
        else:
            try:
                choice_idx = int(user_input) - 1
                if 0 <= choice_idx < len(current_node.choices):
                    selected_choice = current_node.choices[choice_idx]
                    
                    # Build context that clearly shows what the student wants to learn
                    context = f"""The student chose: "{selected_choice}"

Previous context: {current_node.teacher_message}

Now teach them about: {selected_choice}"""
                    
                    # Generate new response based on choice
                    new_msg, new_choices = generate_dialogue_response(
                        ai_client, 
                        topic,
                        context,
                        max_sentences
                    )
                    
                    # Add new node
                    new_node_id = dialogue_tree.add_node(
                        teacher_message=new_msg,
                        choices=new_choices,
                        parent_id=current_node.id
                    )
                    
                    # Navigate to new node
                    dialogue_tree.navigate_to(new_node_id)
                    print()
                    
                else:
                    print("Invalid choice. Please try again.")
                    print()
                    
            except ValueError:
                print("Please enter a number, B (back), or X (exit).")
                print()
            except KeyboardInterrupt:
                print("\n\n[Teacher]: Goodbye!")
                break
    
    # Save dialogue tree
    try:
        # Ensure dialogue_history folder exists
        os.makedirs("dialogue_history", exist_ok=True)
        
        filename = f"dialogue_history/dialogue_history_{topic.replace(' ', '_').lower()}.json"
        dialogue_tree.save_to_file(filename)
        print(f"\n✓ Conversation saved to: {filename}")
    except Exception as e:
        print(f"\nNote: Could not save conversation: {e}")
    
    print()
    print("=" * 60)
    print("Thank you for learning with AI Teacher!")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
