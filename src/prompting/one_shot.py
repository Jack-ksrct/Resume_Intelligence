EXAMPLE='''Example input: Resume says "Built Python scripts for data cleaning."\nExample output: {"skills":["Python"],"experience":[],"projects":[]}'''
def prompt(text): return EXAMPLE+"\n\nNow analyze the following resume using the same format. Do not infer unsupported facts.\n"+text
