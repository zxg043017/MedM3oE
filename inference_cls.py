import os
import time 
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, ConfusionMatrixDisplay
import json

from model.CLS.mm_classification_Foundation_model_plus import Foundation_Model_Classification
import argparse
from utils.MM_CLS_TAO_data_utils import get_loader
import ast
from torch.cuda.amp import GradScaler, autocast
from utils.metrics import *
from collections import OrderedDict
from torchcam.methods import SmoothGradCAMpp

parser = argparse.ArgumentParser(description="VLM cls pipeline")
parser.add_argument('--model_name', default="", type=str)
parser.add_argument("--a_min", default=-175.0, type=float, help="a_min in ScaleIntensityRanged")
parser.add_argument("--a_max", default=250.0, type=float, help="a_max in ScaleIntensityRanged")
parser.add_argument("--b_min", default=0.0, type=float, help="b_min in ScaleIntensityRanged")
parser.add_argument("--b_max", default=1.0, type=float, help="b_max in ScaleIntensityRanged")
parser.add_argument("--space_x", default=1.5, type=float, help="spacing in x direction")
parser.add_argument("--space_y", default=1.5, type=float, help="spacing in y direction")
parser.add_argument("--space_z", default=2.0, type=float, help="spacing in z direction")
parser.add_argument("--roi_x", default=128, type=int, help="roi size in x direction")
parser.add_argument("--roi_y", default=128, type=int, help="roi size in y direction")
parser.add_argument("--roi_z", default=128, type=int, help="roi size in z direction")
parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float, help="RandRotate90d aug probability")
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="RandScaleIntensityd aug probability")
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="RandShiftIntensityd aug probability")
parser.add_argument("--data_dir", default="./dataset/mm_tao_cls/", type=str, help="dataset directory")
parser.add_argument("--json_list", default="mm_tao_cls_4_label.json", type=str, help="dataset json file")
parser.add_argument("--out_channels", default=4, type=int, help="number of output channels")
parser.add_argument('--pretrain_dir', default=f"./pretrained_models/Foundation_model.pth", type=str)
parser.add_argument('--CLIP_text_pretrain_dir', default=f"./Text-emmbedding-gen/TAO_clip_txt_encoding.pth",
                    type=str)
parser.add_argument('--Bert_text_pretrain_dir', default=f"./Text-emmbedding-gen/TAO_bert_txt_encoding.pth",
                    type=str)
parser.add_argument("--logdir", default="VLM_tao_cls_4", type=str, help="directory to save the tensorboard logs")
parser.add_argument("--gpu", default=0, type=int, help="number of gpu")
parser.add_argument("--distributed", action="store_true", help="start distributed training")
parser.add_argument("--workers", default=1, type=int, help="number of workers")
parser.add_argument("--feature_size", default=48, type=int, help="feature size")
parser.add_argument("--in_channels", default=1, type=int, help="number of input channels")
parser.add_argument('--text_encoding_type', default='word_embedding', choices=['word_embedding','rand_embedding', 'None'],
                    help='the type of encoding: rand_embedding or word_embedding')
parser.add_argument('--text_prompt_name', default='Bert_embedding', choices=['CLIP_embedding','Bert_embedding', 'None'], help='text embedding type')
parser.add_argument('--use_text_prompt', default=0, type=int)
parser.add_argument('--text_prompt_loss', default=1, type=int)
parser.add_argument('--fusion_module', default='Cross_Attention', choices=['DoubleAttention', 'Attention_Fusion', 'Cross_Attention', 'SingleAttention', 'Concat_Fusion'])
parser.add_argument('--res_depth', default=50, type=int, choices=[18, 34, 50, 101, 152])
parser.add_argument("--rank", default=0, type=int, help="node rank for distributed training")
parser.add_argument("--noamp", action="store_true", help="do NOT use amp for training")
parser.add_argument('--results-dir', default='./output/TAO_CLS/', type=str, metavar='FILENAME',
                    help='Output csv file for validation results (summary)')
parser.add_argument('--val_anno_file', default='./dataset/mm_tao_cls/labels_test.txt', type=str)

def main():
    args = parser.parse_args()

    args.test_mode = True
    args.amp = not args.noamp
    print("zxg")

    ### load dataset
    t1_loader = get_loader(args,train_modality='t1')
    t1c_loader = get_loader(args,train_modality='t1c')
    model = Foundation_Model_Classification(n_class=args.out_channels,
                                            text_prompt=args.use_text_prompt,
                                            fusion_module=args.fusion_module,
                                            text_prompt_name=args.text_prompt_name,
                                            text_encoding=args.text_encoding_type,
                                            res_depth=args.res_depth)

    model.load_params(torch.load(args.pretrain_dir, map_location='cpu')['net'])  # load pretrain model
    args.use_text_prompt = True
    word_embedding = torch.load(args.CLIP_text_pretrain_dir)
    model.VLM_branch.organ_embedding.data = word_embedding.float()
    model.load_state_dict(torch.load(
        "runs/best_TAO_VLM_cls_Bert_Cross_Attention_sw_batch_size:1_use_text_prompt:1_text_prompt_loss:1/model.pt"), strict=False)
    model.cuda(args.gpu)

    inference_cls(model, t1_loader, t1c_loader, args)


def compute_metrics(outputs, targets):
    outputs = torch.cat(outputs, dim=0).detach()
    targets = torch.cat(targets, dim=0).detach()
    pred_score = torch.softmax(outputs, dim=1)
    outputs = outputs.cpu().numpy()
    targets = targets.cpu().numpy()
    pred_score = pred_score.cpu().numpy()
    acc = ACC(outputs, targets)
    f1 = F1_score(outputs, targets)
    recall = Recall(outputs, targets)
    precision = Precision(outputs, targets)
    kappa = Cohen_Kappa(outputs, targets)
    report = cls_report(outputs, targets)
    cm = confusion_matrix(outputs, targets)
    metrics = OrderedDict([
        ('acc', acc),
        ('f1', f1),
        ('recall', recall),
        ('precision', precision),
        ('kappa', kappa),
        ('confusion matrix', cm),
        ('classification report', report),
    ])
    return metrics, pred_score
def write_results2txt(results_dir, results):
    results_file = os.path.join(results_dir, 'results.txt')
    file = open(results_file, 'w')
    file.write(results)
    file.close()

def write_score2json(score_info, args):
    score_info = score_info.astype(np.float64)
    score_list = []
    anno_info = np.loadtxt(args.val_anno_file, dtype=np.str_)
    for idx, item in enumerate(anno_info):
        id = item[0].rsplit('/', 1)[-1]
        tmp = item[1]
        # label = int(item[1])
        label = item[1]+item[2]+item[3]+item[4]
        score = list(score_info[idx])
        tmp1 = max(score)
        # pred = score.index(max(score))
        pred = score
        pred_info = {
            'image_id': id,
            'label': label,
            'prediction': pred,
            'score': score,
        }
        score_list.append(pred_info)
    json_data = json.dumps(score_list, indent=4)
    file = open(os.path.join(args.results_dir, 'score.json'), 'w')
    file.write(json_data)
    file.close()
def inference_cls(model, t1_loader, t1c_loader, args):
    model.eval()
    cam_extractor = SmoothGradCAMpp(model,target_layer=model.blocks2[-1].mlp,input_shape=(8,14,112,112))

    y_true = []
    y_pred = []
    Predictions = []
    Labels = []
    y_pred_prob = []
    eval_time = time.time()
    save_log_dir = args.logdir
    start_time = time.time()
    print("zxg1111")
    with torch.no_grad():
        for idx, (batch_ct, batch_mri) in enumerate(zip(t1_loader, t1c_loader)):
            if isinstance(batch_ct, list) and isinstance(batch_mri, list):
                t1_data, t1_target = batch_ct
                t1c_data, t1c_target = batch_mri
            else:
                t1_data, t1_target, label = batch_ct["img_t1"], batch_ct["mask_t1"], batch_ct["label"]
                unique_label = list({item.split('/')[-1] for item in label})
                parsed_labels = [ast.literal_eval(label) for label in unique_label]
                labels = np.array(parsed_labels, dtype=float)
                labels = torch.FloatTensor(labels)
                t1c_data, t1c_target = batch_mri["img_t1c"], batch_mri["mask_t1c"]
            t1_data, t1_target, t1c_data, t1c_target, labels = t1_data.cuda(args.rank), t1_target.cuda(
                args.rank), t1c_data.cuda(args.rank), t1c_target.cuda(args.rank), labels.cuda(args.rank)
            _, _, h, w, d = t1_target.shape
            with autocast(enabled=args.amp):
                val_preds, _ = model(t1_data, t1c_data)


            Predictions.append(val_preds)
            Labels.append(labels)
            img_name = batch_ct["img_t1_meta_dict"]["filename_or_obj"][0].split("/")[-1]
            y_pred_prob.append(val_preds.cpu().numpy())
            val_preds[val_preds >= 0] = 1
            val_preds[val_preds < 0] = 0

            val_labels = labels.cpu().numpy()
            val_preds = val_preds.detach().cpu().numpy()
            y_true.append(val_labels)
            y_pred.append(val_preds)
            print("names", img_name, "val labels:", val_labels, "preds:", val_preds,
                  'time {:.2f}s'.format(time.time() - start_time))
            # with open(os.path.join(save_log_dir, 'log.txt'), 'a') as f:
            #     print("names", img_name, "val labels:", val_labels, "preds:", val_preds,
            #           'time {:.2f}s'.format(time.time() - start_time), file=f)
            start_time = time.time()






    metrics_results, pred_score = compute_metrics(Predictions, Labels)
    output_str = 'Test Results:\n'
    for key, value in metrics_results.items():
        if key == 'confusion matrix':
            output_str += f'{key}:\n {value}\n'
        elif key == 'classification report':
            output_str += f'{key}:\n {value}\n'
        else:
            output_str += f'{key}: {value}\n'
    os.makedirs(args.results_dir, exist_ok=True)
    write_results2txt(args.results_dir, output_str)
    write_score2json(pred_score, args)
    print(output_str)
    score, score_table = cls_score(y_pred, y_true, y_pred_prob)
    print('Final testing:', 'Score', score,"organ_acc", score_table['organ_acc'], "organ_auc", score_table['organ_auc'], "Organ F1",
          score_table['organ_f1'], 'score_table', score_table, 'time {:.2f}s'.format(time.time() - eval_time))
    # with open(os.path.join(save_log_dir, 'log.txt'), 'a') as f:
    #     print('Final validation', "organ_acc", 'Score', score,
    #           score_table['organ_acc'], "organ_auc", score_table['organ_auc'], "Organ F1",
    #           score_table['organ_f1'], 'score_table', score_table, 'time {:.2f}s'.format(time.time() - eval_time),
    #           file=f)
    return score

def cls_score(pred, label, prob):
    """
    pred:  [[1, 0, 0, 0], [0, 0, 0, 1]]
    label: [[0, 0, 1, 1], [1, 1, 1, 1]]
    """
    # case level
    # case_pred = np.array([np.any(item) for item in pred], dtype=int)
    # case_true = np.array([np.any(item) for item in label], dtype=int)
    # cm = confusion_matrix(case_true, case_pred)
    #
    # case_acc = np.sum(case_pred == case_true) / (len(case_true) + 1e-9)
    # case_sen = tp / (tp + fn + 1e-9)
    # case_prec = tp / (tp + fp + 1e-9)
    # case_f1  = (2*case_prec*case_sen) / (case_prec + case_sen + 1e-9)

    # organ level
    organ_pred = np.array(pred).ravel()
    organ_true = np.array(label).ravel()
    tn, fp, fn, tp = confusion_matrix(organ_true, organ_pred).ravel()

    organ_acc = np.sum(organ_pred == organ_true) / (len(organ_true) + 1e-9)
    organ_sen = tp / (tp + fn + 1e-9)
    organ_prec = tp / (tp + fp + 1e-9)
    organ_f1   = (2*organ_prec*organ_sen) / (organ_prec + organ_sen + 1e-9)
    # AUC for organ-level
    organ_pred_proba = np.array(prob).ravel()  # 使用原始概率
    organ_auc = roc_auc_score(organ_true, organ_pred_proba, multi_class='ovo')

    # 去掉多余维度，得到 [10, 4]
    pred = np.array(pred)
    label = np.array(label)
    pred = pred.squeeze()  # shape: [10, 4]
    label = label.squeeze()  # shape: [10, 4]

    # 初始化结果容器
    accuracies = []
    f1_scores = []

    # 对每个类别分别计算
    num_classes = pred.shape[1]
    # for i in range(num_classes):
    TAO_activity_true = label[:, 0]
    TAO_activity_pred = pred[:, 0]
    Protosis_true = label[:, 1]
    Protosis_pred = pred[:, 1]
    Periorbital_fat_edema_true = label[:, 2]
    Periorbital_fat_edema_pred = pred[:, 2]
    Eyelid_edema_true = label[:, 3]
    Eyelid_edema_pred = pred[:, 3]

    # TAO_activity_pred = np.array([item[0] for item in pred])
    # Protosis_pred = np.array([item[1] for item in pred])
    # Periorbital_fat_edema_pred = np.array([item[2] for item in pred])
    # Eyelid_edema_pred = np.array([item[3] for item in pred])
    #
    # TAO_activity_true = np.array([item[0] for item in label])
    # Protosis_true = np.array([item[1] for item in label])
    # Periorbital_fat_edema_true = np.array([item[2] for item in label])
    # Eyelid_edema_true = np.array([item[3] for item in label])

    tn1, fp1, fn1, tp1 = confusion_matrix(TAO_activity_true, TAO_activity_pred).ravel()
    tn2, fp2, fn2, tp2 = confusion_matrix(Protosis_true, Protosis_pred).ravel()
    tn3, fp3, fn3, tp3 = confusion_matrix(Periorbital_fat_edema_true, Periorbital_fat_edema_pred).ravel()
    tn4, fp4, fn4, tp4 = confusion_matrix(Eyelid_edema_true, Eyelid_edema_pred).ravel()

    TAO_activity_acc = np.sum(TAO_activity_pred == TAO_activity_true) / (len(TAO_activity_true) + 1e-9)
    TAO_activity_sen = tp1 / (tp1 + fn1 + 1e-9)
    TAO_activity_prec = tp1 / (tp1 + fp1 + 1e-9)
    TAO_activity_f1   = (2*TAO_activity_prec*TAO_activity_sen) / (TAO_activity_prec + TAO_activity_sen + 1e-9)

    Protosis_acc = np.sum(Protosis_pred == Protosis_true) / (len(Protosis_true) + 1e-9)
    Protosis_sen = tp2 / (tp2 + fn2 + 1e-9)
    Protosis_prec = tp2 / (tp2 + fp2 + 1e-9)
    Protosis_f1   = (2*Protosis_prec*Protosis_sen) / (Protosis_prec + Protosis_sen + 1e-9)

    Periorbital_fat_edema_acc = np.sum(Periorbital_fat_edema_pred ==Periorbital_fat_edema_true) / (len(Periorbital_fat_edema_true) + 1e-9)
    Periorbital_fat_edema_sen = tp3 / (tp3 + fn3 + 1e-9)
    Periorbital_fat_edema_prec = tp3 / (tp3 + fp3 + 1e-9)
    Periorbital_fat_edema_f1   = (2*Periorbital_fat_edema_prec*Periorbital_fat_edema_sen) / (Periorbital_fat_edema_prec + Periorbital_fat_edema_sen + 1e-9)

    Eyelid_edema_acc = np.sum(Eyelid_edema_pred == Eyelid_edema_true) / (len(Eyelid_edema_true) + 1e-9)
    Eyelid_edema_sen = tp4 / (tp4 + fn4 + 1e-9)
    Eyelid_edema_prec = tp4 / (tp4 + fp4 + 1e-9)
    Eyelid_edema_f1 = (2 * Eyelid_edema_prec * Eyelid_edema_sen) / (Eyelid_edema_prec + Eyelid_edema_sen + 1e-9)

    score_table = {
        "organ_acc": organ_acc,
        "organ_sensitive": organ_sen,
        "organ_precision": organ_prec,
        "organ_f1": organ_f1,
        "organ_auc": organ_auc,

        "TAO_activity_acc": TAO_activity_acc,
        "TAO_activity_sensitive": TAO_activity_sen,
        "TAO_activity_precision": TAO_activity_prec,
        "TAO_activity_f1": TAO_activity_f1,
        "Protosis_acc": Protosis_acc,
        "Protosis_sensitive": Protosis_sen,
        "Protosis_precision": Protosis_prec,
        "Protosis_f1": Protosis_f1,
        "Periorbital_fat_edema_acc": Periorbital_fat_edema_acc,
        "Periorbital_fat_edema_sensitive": Periorbital_fat_edema_sen,
        "Periorbital_fat_edema_precision": Periorbital_fat_edema_prec,
        "Periorbital_fat_edema_f1": Periorbital_fat_edema_f1,
        "Eyelid_edema_acc": Eyelid_edema_acc,
        "Eyelid_edema_sensitive": Eyelid_edema_sen,
        "Eyelid_edema_precision": Eyelid_edema_prec,
        "Eyelid_edema_f1": Eyelid_edema_f1

    }
    score = 0.25 * Protosis_acc + 0.25 * Periorbital_fat_edema_acc + 0.25 * Periorbital_fat_edema_acc + 0.25 * Eyelid_edema_acc
    return score, score_table

if __name__ == "__main__":
    main()


