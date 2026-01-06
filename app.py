from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch 
from src.embedding import EmbeddingGenerator
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.spinner import Spinner
import time

console = Console()

def print_welcome():
    """Display welcome banner"""
    welcome_text = Text("🚀 RAG (Retrieval Augmented Generation) System", style="bold cyan", justify="center")
    console.print(Panel(welcome_text, border_style="cyan", padding=(1, 2)))
    
    info_text = """[yellow]💡 Ask questions about your documents[/yellow]
[green]Commands:[/green]
  • Type your question and press Enter
  • Type [bold]'exit'[/bold] or [bold]'quit'[/bold] to stop
  • Type [bold]'clear'[/bold] to clear screen
"""
    console.print(Panel(info_text, border_style="green", padding=(1, 2)))

def print_response(summary):
    """Display formatted response"""
    response_panel = Panel(
        Text(summary, style="white"),
        title="[bold cyan]📝 Response[/bold cyan]",
        border_style="cyan",
        padding=(1, 2)
    )
    console.print(response_panel)

#example usage

if __name__ == "__main__":
    console.clear()
    print_welcome()
    
    console.print("[yellow]⏳ Loading documents and initializing system...[/yellow]")
    
    with console.status("[bold green]Loading...", spinner="dots"):
        data_directory = "data"
        documents = load_all_documents(data_directory)
        
        store = FaissVectorStore('faiss_store')
        store.load()
        
        rag_search = RAGSearch()
        time.sleep(0.5)
    
    console.print("[bold green]✅ System Ready![/bold green]\n")
    
    query_count = 0
    while True:
        try:
            query_count += 1
            
            # Styled input prompt
            query = console.input(f"\n[bold cyan]Query #{query_count}:[/bold cyan] [green]→[/green] ").strip()
            
            # Check if user wants to exit
            if query.lower() in ['exit', 'quit', 'q']:
                goodbye_text = Text("Thank you for using RAG System!", style="bold yellow", justify="center")
                console.print(Panel(goodbye_text, border_style="yellow", padding=(1, 2)))
                break
            
            # Clear screen command
            if query.lower() == 'clear':
                console.clear()
                print_welcome()
                continue
            
            # Skip empty inputs
            if not query:
                console.print("[red]⚠️  Please enter a valid question.[/red]")
                continue
            
            # Show loading spinner
            with console.status("[bold cyan]Searching and generating response...", spinner="dots"):
                summary = rag_search.search_and_summarize(query, top_k=3)
            
            # Display response
            print_response(summary)
            
        except KeyboardInterrupt:
            console.print("\n[yellow]⚠️  Interrupted by user[/yellow]")
            goodbye_text = Text("Goodbye!", style="bold yellow", justify="center")
            console.print(Panel(goodbye_text, border_style="yellow", padding=(1, 2)))
            break
        except Exception as e:
            console.print(f"[red]❌ Error: {str(e)}[/red]")
