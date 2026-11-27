EXAMPLES='''Example 1 input: "BSc Computer Science; used Java."\nExample 1 output: {"education":["BSc Computer Science"],"skills":["Java"]}\nExample 2 input: "Created a SQL sales dashboard."\nExample 2 output: {"projects":["SQL sales dashboard"],"skills":["SQL"]}'''
def prompt(text): return EXAMPLES+"\n\nAnalyze the next resume. Return JSON and include only directly supported items.\n"+text
