"""Initial Receiver messages shared by training and evaluation preparation."""
from data_collection.fix_eto_instructions import fix_instruction


PLAN_INTRO = 'Now, you are given a step-by-step plan to complete this task as follow: '
STEP0_NO_COMM = 'step0_no_comm'
PROMPT_VERSION = 'eto-actions-v2'


def require_no_plan(messages):
    for message in messages:
        if any(marker in message['content'] for marker in (PLAN_INTRO.rstrip(), '<bop>', '<eop>')):
            raise ValueError('Step 0 no-communication input contains planning markup')


def initial_messages(instruction, task, *, no_comm):
    if no_comm:
        instruction = fix_instruction(instruction)
    content = instruction + '\n' + task
    if not no_comm:
        content += '\n' + PLAN_INTRO
    messages = [{'role': 'system', 'content': 'You are a helpful assistant.'},
                {'role': 'user', 'content': content}]
    if no_comm:
        require_no_plan(messages)
    return messages
