from langchain_ollama import ChatOllama


DEFAULT_PARAMETERS = {
    "decoding_method": "sample",
    "max_new_tokens": 512,
    "min_new_tokens": 1,
    "temperature": 0.5,
    "top_k": 50,
    "top_p": 1,
}


def llm(
    model_id: str = "phi3:mini",
    temperature: float = 0.5,
    max_tokens: int = 512,
    min_tokens: int = 1,
    top_k: int = 50,
    top_p: float = 1,
    parameters: dict | None = None,
):
    settings = dict(DEFAULT_PARAMETERS)
    settings.update(
        {
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "min_new_tokens": min_tokens,
            "top_k": top_k,
            "top_p": top_p,
        }
    )
    if parameters:
        settings.update(parameters)

    return ChatOllama(
        model=model_id,
        temperature=settings["temperature"],
        num_predict=settings["max_new_tokens"],
        top_k=settings["top_k"],
        top_p=settings["top_p"],
    )


def create_llm(
    model_id="phi3:mini",
    temperature=0.5,
    max_tokens=512,
    min_tokens=1,
    top_k=50,
    top_p=1,
    parameters=None,
):
    """Create the chat model used by the application."""
    return llm(
        model_id=model_id,
        temperature=temperature,
        max_tokens=max_tokens,
        min_tokens=min_tokens,
        top_k=top_k,
        top_p=top_p,
        parameters=parameters,
    )

def remove_non_ascii(text):
    return ''.join(i for i in text if ord(i) < 128)


def product_assistant(ascii_transcript):
    system_prompt = """You are an intelligent assistant specializing in financial products;
    your task is to process transcripts of earnings calls, ensuring that all references to
     financial products and common financial terms are in the correct format. For each
     financial product or common term that is typically abbreviated as an acronym, the full term 
    should be spelled out followed by the acronym in parentheses. For example, '401k' should be
     transformed to '401(k) retirement savings plan', 'HSA' should be transformed to 'Health Savings Account (HSA)' , 'ROA' should be transformed to 'Return on Assets (ROA)', 'VaR' should be transformed to 'Value at Risk (VaR)', and 'PB' should be transformed to 'Price to Book (PB) ratio'. Similarly, transform spoken numbers representing financial products into their numeric representations, followed by the full name of the product in parentheses. For instance, 'five two nine' to '529 (Education Savings Plan)' and 'four zero one k' to '401(k) (Retirement Savings Plan)'. However, be aware that some acronyms can have different meanings based on the context (e.g., 'LTV' can stand for 'Loan to Value' or 'Lifetime Value'). You will need to discern from the context which term is being referred to  and apply the appropriate transformation. In cases where numerical figures or metrics are spelled out but do not represent specific financial products (like 'twenty three percent'), these should be left as is. Your role is to analyze and adjust financial product terminology in the text. Once you've done that, produce the adjusted transcript and a list of the words you've changed"""

    # Concatenate the system prompt and the user transcript
    prompt_input = system_prompt + "\n" + ascii_transcript

    # Create a messages object
    template = [
        {
            "role": "user",
            "content": prompt_input
        }
    ]

    # Construct the model ID using the specified model size
    model_id = f"phi3:mini"  # You can change 'mini' to 'base', 'large', etc. based on your needs
    
    # Configure the parameters for model behavior
    params = {
        "decoding_method": "sample",
        "max_new_tokens": 512,
        "min_new_tokens": 1,
        "temperature": 0.5,
        "top_k": 50,
        "top_p": 1,
    }
    
    # Initialize the model inference object
    llm_model = create_llm(model_id=model_id, parameters=params)
    
    # Send the input messages to the model and retrieve its response
    response = llm_model.invoke(messages)
    
    # Extract and return the content of the model's first response choice
    return response.content



if __name__ == "__main__":
    # Example usage
    transcript = "In this quarter, we saw a significant increase in our 401k and HSA enrollments, with a 20 percent growth in our 529 plans as well."
    resp = product_assistant(transcript)
    print(resp)