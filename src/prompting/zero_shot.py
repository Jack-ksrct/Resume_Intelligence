def prompt(text,task="resume analysis"):
    return f"Perform {task}. Return only evidence-supported facts as JSON.\n\nINPUT:\n{text}"
