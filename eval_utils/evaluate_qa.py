import os, time, json, re
import torch
from collections import OrderedDict

import libs.capeval.bleu.bleu as capblue
import libs.capeval.cider.cider as capcider
import libs.capeval.rouge.rouge as caprouge
import libs.capeval.meteor.meteor as capmeteor
from libs.capeval.tokenizer import ptb_tokenize

# from libs.box_util import box3d_iou_batch_tensor
from libs.misc import SmoothedValue
# from libs.proposal_parser import parse_predictions
from libs.dist import (
    is_primary,
    barrier,
    all_gather_dict
)


def clean_answer(answer: str) -> str:
    """ScanQA/SQA3D answer normalization used by the official evaluators."""
    answer = answer.lower().strip().replace('’', "'").replace('ç', 'c')
    for wrong, correct in {
        'letf': 'left', 'let': 'left', 'tehre': 'there',
        'rigth': 'right', 'rght': 'right', 'behine': 'behind',
        'chai': 'chair', 'wasing': 'washing', 'waslked': 'walked',
        'backwards': 'backward',
    }.items():
        answer = re.sub(rf'\b{wrong}\b', correct, answer)
    answer = re.sub(r'\boclock\b', "o'clock", answer)
    answer = re.sub(r"\bo'\s+clock\b", "o'clock", answer)
    answer = re.sub(r"[^a-z0-9,'\s\-:]+", '', answer)
    number_words = (
        'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven',
        'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen',
        'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen',
        'nineteen', 'twenty',
    )
    answer = re.sub(r'\bnone\b', 'zero', answer)
    for number, word in enumerate(number_words):
        answer = re.sub(rf'\b{number}\b', word, answer)
    answer = re.sub(r'\b23\b', 'twenty-three', answer)
    answer = re.sub(r'\b([a-z]+)[0-9]\b', r'\1', answer)
    answer = re.sub(r'\b(?:a|an|the)\s+([a-z]+)', r'\1', answer)
    return re.sub(r'\s+', ' ', answer).strip()

def _relaxed_qa_texts(corpus: dict, candidates: dict):
    """NONSTANDARD noun normalization + question-aware reference augmentation.

    Inputs must already be PTB-tokenized (caption metrics) or clean_answer'd
    (EM). Never remove predicted attributes or choose references by prediction.
    Empty dictionaries can be used to check dependencies before generation.
    """
    try:
        from nltk.stem import WordNetLemmatizer
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize('cabinets', pos='n')
    except (ImportError, LookupError) as exc:
        raise RuntimeError(
            'Relaxed QA evaluation needs nltk and WordNet. Run in this environment: '
            'python -m pip install nltk==3.9.2 ; python -m nltk.downloader wordnet'
        ) from exc
    protected = {'as', 'has', 'its', 'does', 'was', 'is', 'us'}
    modifiers = set('''a an the black white gray grey brown red green blue yellow orange
        pink purple violet beige tan cream silver golden gold dark light navy wooden wood
        metal metallic plastic glass stainless steel leather fabric cloth padded upholstered
        large small big little tall short long wide narrow round rectangular square circular
        oval cylindrical triangular horizontal vertical bright patterned spotted folded
        open closed kitchen office dining coffee end bedside'''.split())
    refs, preds = {}, {}
    for key in candidates:
        for source, target in ((corpus, refs), (candidates, preds)):
            target[key] = [' '.join(
                'vase' if word == 'vases' else word if word in protected
                else lemmatizer.lemmatize(word, pos='n') for word in text.split()
            ) for text in source[key]]
        # ScanQA: val-scene0011-13-question; SQA3D: numeric_id-question.
        # Remove only the identifier, retaining hyphens inside the question.
        question = re.sub(r'^(?:(?:train|val|test)-[^-]+-\d+|\d+)-', '', str(key)).lower()
        eligible = bool(re.search(r'\bwhat\b', question)) and not re.search(
            r'\b(color|colour|shape|shaped|shade|finish|texture|material|number|many|much|'
            r'size|type|kind|made|how|which|where)\b|look like', question)
        if eligible:
            # Retain original reference multiplicity; append unique short forms.
            for text in list(refs[key]):
                words = text.split()
                index = 0
                while index < len(words) and words[index] in modifiers:
                    index += 1
                    short = ' '.join(words[index:])
                    if short and short not in refs[key]:
                        refs[key].append(short)
    return refs, preds


def score_captions(corpus: dict, candidates: dict):
    if not candidates or corpus.keys() != candidates.keys():
        raise ValueError('QA scoring requires nonempty predictions and matching reference keys.')
    if any(len(values) != 1 for values in candidates.values()) or any(not values for values in corpus.values()):
        raise ValueError('QA scoring requires one prediction and at least one reference per question.')
    # Keep standard caption preprocessing unchanged. Relaxed scores have their
    # own names and inputs; neither raw strings nor checkpoint criteria change.
    em_refs, em_preds = _relaxed_qa_texts(
        {key: [clean_answer(ref) for ref in corpus[key]] for key in candidates},
        {key: [clean_answer(pred[0])] for key, pred in candidates.items()},
    )
    # All per-sample arrays follow candidates, even for reordered inputs.
    corpus = ptb_tokenize({key: corpus[key] for key in candidates})
    candidates = ptb_tokenize(candidates)
    relaxed_corpus, relaxed_candidates = _relaxed_qa_texts(corpus, candidates)
    score_per_caption, eval_metric, messages = {}, {}, []
    meteor_scorer = capmeteor.Meteor()
    try:
        for suffix, refs, preds in (('', corpus, candidates),
                                    ('_relaxed', relaxed_corpus, relaxed_candidates)):
            bleu = capblue.Bleu(4).compute_score(refs, preds)
            # Recompute IDF over the complete corpus for each protocol.
            cider = capcider.Cider().compute_score(refs, preds)
            rouge = caprouge.Rouge().compute_score(refs, preds)
            meteor = meteor_scorer.compute_score(refs, preds)
            results = [(f'bleu-{n+1}', f'BLEU-{n+1}', bleu[0][n], bleu[1][n])
                       for n in range(4)] + [
                ('cider', 'CiDEr', cider[0], cider[1]),
                ('rouge', 'Rouge', rouge[0], rouge[1]),
                ('meteor', 'METEOR', meteor[0], meteor[1]),
            ]
            for key, label, mean, scores in results:
                score_per_caption[key + suffix] = [float(s) for s in scores]
                if key not in ('bleu-1', 'bleu-2', 'bleu-3'):
                    eval_metric[label + suffix] = float(mean)
                tag = f'{label}{suffix}' + (' / NONSTANDARD' if suffix else '')
                messages.append(f'[{tag}] Mean: {mean:.4f}, Max: {max(scores):.4f}, Min: {min(scores):.4f}')
    finally:
        meteor_scorer.close()
    score_per_caption['em1_relaxed'] = [float(em_preds[key][0] in em_refs[key]) for key in candidates]
    eval_metric['EM1_relaxed'] = sum(score_per_caption['em1_relaxed']) / len(candidates)
    messages.append(f"[EM1_relaxed / NONSTANDARD] Mean: {eval_metric['EM1_relaxed']:.4f}")
    return score_per_caption, '\n'.join(messages), eval_metric

@torch.no_grad()
def evaluate(
    args,
    curr_epoch,
    model,
    dataset_config,
    dataset_loader,
    logout=print,
    curr_train_iter=-1,
):
    
    # Fail on missing WordNet before expensive model generation, on every rank.
    _relaxed_qa_texts({}, {})
    # prepare ground truth caption labels
    print("preparing corpus...")
    
    annotations = dataset_loader.dataset.annotations
    corpus = {
        '-'.join((str(anno['question_id']), anno['question'])): anno['answers'] \
            for anno in annotations
    }
    task_name = dataset_loader.dataset.task_name
    candidates = {}
    generation_stats = {}
    ### initialize and prepare for evaluation
    tokenizer = dataset_loader.dataset.tokenizer
    net_device = next(model.parameters()).device
    num_batches = len(dataset_loader)

    time_delta = SmoothedValue(window_size=10)
    
    model.eval()
    barrier()
    
    epoch_str = f"[{curr_epoch}/{args.max_epoch}]" if curr_epoch > 0 else ""
    
    
    for curr_iter, batch_data_label in enumerate(dataset_loader):
        
        curr_time = time.time()
        for key in batch_data_label:
            if torch.is_tensor(batch_data_label[key]):
                batch_data_label[key] = batch_data_label[key].to(net_device)
        
        model_input = {
            'point_clouds': batch_data_label['point_clouds'],
            'point_cloud_dims_min': batch_data_label['point_cloud_dims_min'],
            'point_cloud_dims_max': batch_data_label['point_cloud_dims_max'],
            'instruction': batch_data_label['instruction'],
            'instruction_mask': batch_data_label['instruction_mask'],
            'gt_box_corners': batch_data_label['gt_box_corners'],
            'gt_box_present': batch_data_label['gt_box_present'],
            'gt_box_sem_cls_label': batch_data_label['gt_box_sem_cls_label'],
            'gt_object_ids': batch_data_label['gt_object_ids'],
            'instance_labels': batch_data_label['instance_labels'],
        }
        for key in ('box_query', 'box_mask', 'target_obj_ids'):
            if key in batch_data_label:
                model_input[key] = batch_data_label[key]

        raw = model(model_input, is_eval=True, task_name='qa')
        
        outputs = dict(
            output_ids=raw["output_ids"],
        )
        
        outputs = all_gather_dict(outputs)
        sample_index = all_gather_dict({
            'scan_idx': batch_data_label['scan_idx']
        })['scan_idx'].cpu().tolist()
        
        output_ids = outputs["output_ids"]  # batch x max_length
        answers = tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )
        
        for idx in range(output_ids.shape[0]):
            anno = annotations[sample_index[idx]]
            key = '-'.join((str(anno['question_id']), anno['question']))
            answer = answers[idx]
            answer = ' '.join(filter(lambda w: w, answer.split(' ')))
            candidates[key] = [answer]
            generation_stats[key] = (
                int(not bool((output_ids[idx] == tokenizer.eos_token_id).any())),
                int(not answer.strip()),
                int('<think>' in answer or '</think>' in answer),
            )

        # Memory intensive as it gathers point cloud GT tensor across all ranks
        time_delta.update(time.time() - curr_time)
        
        if is_primary() and curr_iter % args.log_every == 0:
            mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            logout(
                f"Evaluate {epoch_str}; Batch [{curr_iter}/{num_batches}]; "
                f"Evaluating on iter: {curr_train_iter}; "
                f"Iter time {time_delta.avg:0.2f}; Mem {mem_mb:0.2f}MB"
            )
        barrier()
    
    # end of forward pass traversion
    if set(candidates) != set(corpus):
        raise RuntimeError(
            f'QA evaluation coverage mismatch: {len(candidates)}/{len(corpus)} questions. '
            'Refusing to score a partial validation set.'
        )
    if is_primary():
        capped, empty, thinking = map(sum, zip(*generation_stats.values()))
        logout(
            f'[QA generation] n={len(candidates)}; token_limit_without_eos={capped}; '
            f'empty={empty}; thinking_markers={thinking}'
        )
        # Preserve expensive generation results even if Java/assets fail.
        with open(os.path.join(args.checkpoint_dir, task_name + "_qa_corpus_val.json"), "w") as f:
            json.dump(corpus, f, indent=4)
        with open(os.path.join(args.checkpoint_dir, task_name + "_qa_pred_val.json"), "w") as f:
            json.dump(candidates, f, indent=4)
    score_per_caption, message, eval_metric = score_captions(
        OrderedDict([(key, corpus[key]) for key in candidates]), candidates
    )
    exact = []
    refined = []
    type_scores = {idx: [0, 0, 0] for idx in range(6)}
    annotation_by_key = {
        '-'.join((str(anno['question_id']), anno['question'])): anno
        for anno in annotations
    }
    for key, prediction in candidates.items():
        pred = clean_answer(prediction[0])
        refs = {clean_answer(answer) for answer in corpus[key]}
        is_exact = float(pred in refs)
        pred_compact = ''.join(pred.split())
        is_refined = is_exact or float(bool(pred_compact) and any(
            pred_compact in ''.join(ref.split())
            or ''.join(ref.split()) in pred_compact
            for ref in refs if ref
        ))
        exact.append(is_exact)
        refined.append(is_refined)
        if task_name == 'sqa3d':
            question_type = int(annotation_by_key[key]['question_type'])
            type_scores[question_type][0] += int(is_exact)
            type_scores[question_type][1] += int(is_refined)
            type_scores[question_type][2] += 1
    eval_metric['EM1'] = sum(exact) / max(len(exact), 1)
    eval_metric['EM1_refined'] = sum(refined) / max(len(refined), 1)
    eval_metric['ExactMatch'] = eval_metric['EM1']
    message += (
        f"\n[EM1] Mean: {eval_metric['EM1']:.4f}"
        f"\n[EM1 refined] Mean: {eval_metric['EM1_refined']:.4f}"
    )
    if task_name == 'sqa3d':
        for question_type, (em, refined_em, count) in type_scores.items():
            eval_metric[f'EM_type{question_type}'] = em / max(count, 1)
            eval_metric[f'EM_refined_type{question_type}'] = refined_em / max(count, 1)
            message += (
                f"\n[SQA3D type {question_type}] EM: "
                f"{eval_metric[f'EM_type{question_type}']:.4f}; refined: "
                f"{eval_metric[f'EM_refined_type{question_type}']:.4f}; n={count}"
            )
    
    if is_primary():
        logout("\n----------------------Evaluation-----------------------\n")
        logout(message)
        
        with open(os.path.join(args.checkpoint_dir, task_name + "_qa_pred_gt_val.json"), "w") as f:
            pred_gt_val = {}
            for scene_object_id, scene_object_id_key in enumerate(candidates):
                pred_gt_val[scene_object_id_key] = {
                    'pred': candidates[scene_object_id_key],
                    'gt': corpus[scene_object_id_key],
                    'score': {
                        'bleu-1': score_per_caption['bleu-1'][scene_object_id],
                        'bleu-2': score_per_caption['bleu-2'][scene_object_id],
                        'bleu-3': score_per_caption['bleu-3'][scene_object_id],
                        'bleu-4': score_per_caption['bleu-4'][scene_object_id],
                        'CiDEr': score_per_caption['cider'][scene_object_id],
                        'rouge': score_per_caption['rouge'][scene_object_id],
                        'meteor': score_per_caption['meteor'][scene_object_id]
                    },
                    'score_relaxed': {
                        ('CiDEr' if metric == 'cider_relaxed' else metric.removesuffix('_relaxed')): values[scene_object_id]
                        for metric, values in score_per_caption.items() if metric.endswith('_relaxed')
                    },
                }
            json.dump(pred_gt_val, f, indent=4)
            
    eval_metric.update({f'{task_name}_{key}': value for key, value in eval_metric.items()})
    return eval_metric
