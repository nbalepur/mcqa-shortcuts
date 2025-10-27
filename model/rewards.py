import re
import json
from abc import ABC, abstractmethod
from model.enums import RewardType

class Reward(ABC):

    @abstractmethod
    def get_rewards(self):
        pass

class MCQAReward(Reward):

    def mcqa_reward_func(self, completions, **kwargs):
        scores = []

        for idx, completion in enumerate(completions):

            #completion = '<think>' + completion.strip()
            completion = completion[0]["content"]

            if idx == 0:
                print(completion, flush=True)

            score = 0.0


            try:
                # Find all matches
                think_tags = re.findall(r"<reasoning>(.*?)</reasoning>", completion, re.DOTALL | re.IGNORECASE)
                answer_tags = re.findall(r"<answer letter>(.*?)</answer letter>", completion, re.DOTALL | re.IGNORECASE)

                # formatting rewards
                if len(think_tags) > 0:
                    score += 0.125
                if len(answer_tags) > 0:
                    score += 0.125
                if len(think_tags) == 1:
                    score += 0.125
                if len(answer_tags) == 1:
                    score += 0.125   

                if len(think_tags) == 1 and len(answer_tags) == 1:
                    reasoning = think_tags[0].strip()
                    answer = answer_tags[0].replace('(', '').replace(')', '').strip().upper()

                    if len(reasoning) > 100:
                        score += 0.25  # reward for longer/meaningful reasoning

                    if answer in {'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'}:
                        score += 0.5  # reward for valid answer choice (letter)

                    if answer == kwargs['answer'][idx].strip().upper():
                        score += 2.0  # reward for correct answer

                # Penalize for any text after the <answer> tags
                if len(answer_tags) > 0:
                    outside_text = ''.join(completion.split('</answer letter>')[1:])
                    score -= 0.001 * len(outside_text)  # length penalty
                
                # Penalize for any text before the <think> tags
                if len(think_tags) > 0:
                    outside_text = completion.split('<reasoning>')[0]
                    score -= 0.001 * len(outside_text)  # length penalty

            except Exception as e:
                print("Reward Model Error:", e, flush=True)
                pass

            scores.append(score)

        print(scores, flush=True)
        return scores
    
    def get_rewards(self):
        return [self.mcqa_reward_func]


class RewardFactory:

    def __init__(self, args):
        pass

    def get_reward(self, reward_type):
        if reward_type == RewardType.mcqa:
            return MCQAReward()
        else:
            raise ValueError(f"Unsupported Reward type: {reward_type}")