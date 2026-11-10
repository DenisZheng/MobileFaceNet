import math
import os
import pickle
import tarfile
import time

import cv2 as cv
import numpy as np
import scipy.stats
import torch
from PIL import Image
from matplotlib import pyplot as plt
from tqdm import tqdm

from config import device
from data_gen import data_transforms
from facenet_utils import align_face, get_central_face_attributes, get_all_face_attributes, draw_bboxes, ensure_folder

angles_file = 'data/angles.txt'
lfw_pickle = 'data/lfw_funneled.pkl'
lfw_extracted_dir = 'data/lfw_extracted'
transformer = data_transforms['val']


def get_pre_aligned_pairs():
    """Read 3,000 positive and 3,000 negative pairs from extracted LFW bins."""
    pairs = []
    for kind, label in (('same', '1'), ('diff', '0')):
        folder = os.path.join(lfw_extracted_dir, kind)
        if not os.path.isdir(folder):
            raise FileNotFoundError('missing pre-aligned LFW directory: {}'.format(folder))
        grouped = {}
        for filename in os.listdir(folder):
            if not filename.lower().endswith('.jpg'):
                continue
            try:
                stem, side = os.path.splitext(filename)[0].rsplit('_', 1)
            except ValueError:
                raise ValueError('unexpected pre-aligned LFW filename: {}'.format(filename))
            if side not in ('1', '2'):
                raise ValueError('unexpected pre-aligned LFW pair suffix: {}'.format(filename))
            pair = grouped.setdefault(stem, {})
            if side in pair:
                raise ValueError('duplicate pre-aligned LFW pair side: {}'.format(filename))
            pair[side] = os.path.join(folder, filename)
        if len(grouped) != 3000 or any(set(pair) != {'1', '2'} for pair in grouped.values()):
            raise ValueError('{} must contain 3,000 complete pairs'.format(folder))
        for stem in sorted(grouped):
            pairs.append((grouped[stem]['1'], grouped[stem]['2'], label))
    if len(pairs) != 6000:
        raise ValueError('expected 6,000 pre-aligned LFW pairs, got {}'.format(len(pairs)))
    return pairs


def extract(filename):
    with tarfile.open(filename, 'r') as tar:
        tar.extractall('data')


def process():
    subjects = [d for d in os.listdir('data/lfw_funneled') if os.path.isdir(os.path.join('data/lfw_funneled', d))]
    assert (len(subjects) == 5749), "Number of subjects is: {}!".format(len(subjects))

    print('Collecting file names...')
    file_names = []
    for i in tqdm(range(len(subjects))):
        sub = subjects[i]
        folder = os.path.join('data/lfw_funneled', sub)
        files = [f for f in os.listdir(folder) if
                 os.path.isfile(os.path.join(folder, f)) and f.lower().endswith('.jpg')]
        for file in files:
            filename = os.path.join(folder, file)
            file_names.append({'filename': filename, 'class_id': i, 'subject': sub})

    assert (len(file_names) == 13233), "Number of files is: {}!".format(len(file_names))

    print('Aligning faces...')
    samples = []
    for item in tqdm(file_names):
        filename = item['filename']
        class_id = item['class_id']
        sub = item['subject']
        is_valid, bounding_boxes, landmarks = get_central_face_attributes(filename)

        if is_valid:
            samples.append(
                {'class_id': class_id, 'subject': sub, 'full_path': filename, 'bounding_boxes': bounding_boxes,
                 'landmarks': landmarks})

    with open(lfw_pickle, 'wb') as file:
        save = {
            'samples': samples
        }
        pickle.dump(save, file, pickle.HIGHEST_PROTOCOL)


def get_image(samples, file):
    filtered = [sample for sample in samples if file in sample['full_path'].replace('\\', '/')]
    assert (len(filtered) == 1), 'len(filtered): {} file:{}'.format(len(filtered), file)
    sample = filtered[0]
    full_path = sample['full_path']
    landmarks = sample['landmarks']
    img = align_face(full_path, landmarks)  # BGR
    return img


def transform(img, flip=False):
    if flip:
        img = cv.flip(img, 1)
    img = img[..., ::-1]  # RGB
    img = Image.fromarray(img, 'RGB')  # RGB
    img = transformer(img)
    img = img.to(device)
    return img


def feature_from_image(model, img):
    imgs = torch.zeros([2, 3, 112, 112], dtype=torch.float, device=device)
    imgs[0] = transform(img.copy(), False)
    imgs[1] = transform(img.copy(), True)
    with torch.no_grad():
        output = model(imgs)
    feature = output[0].cpu().numpy() + output[1].cpu().numpy()
    return feature / np.linalg.norm(feature)


def get_feature(model, samples, file):
    return feature_from_image(model, get_image(samples, file))


def get_feature_pre_aligned(model, filename):
    img = cv.imread(filename)
    if img is None:
        raise FileNotFoundError('cannot read pre-aligned LFW image: {}'.format(filename))
    if img.shape[:2] != (112, 112):
        raise ValueError('expected 112x112 pre-aligned LFW image: {} {}'.format(filename, img.shape))
    return feature_from_image(model, img)


def evaluate(model):
    model.eval()

    with open(lfw_pickle, 'rb') as file:
        data = pickle.load(file)

    samples = data['samples']

    filename = 'data/lfw_test_pair.txt'
    with open(filename, 'r') as file:
        lines = file.readlines()

    angles = []

    elapsed = 0

    for line in tqdm(lines):
        tokens = line.split()

        start = time.time()
        x0 = get_feature(model, samples, tokens[0])
        x1 = get_feature(model, samples, tokens[1])
        end = time.time()
        elapsed += end - start

        cosine = np.dot(x0, x1)
        cosine = np.clip(cosine, -1.0, 1.0)
        theta = math.acos(cosine)
        theta = theta * 180 / math.pi
        is_same = tokens[2]
        angles.append('{} {}\n'.format(theta, is_same))

    print('elapsed: {} ms'.format(elapsed / (6000 * 2) * 1000))

    with open('data/angles.txt', 'w') as file:
        file.writelines(angles)


def evaluate_pre_aligned(model):
    model.eval()
    pairs = get_pre_aligned_pairs()
    angles = []
    elapsed = 0

    for file0, file1, is_same in tqdm(pairs):
        start = time.time()
        x0 = get_feature_pre_aligned(model, file0)
        x1 = get_feature_pre_aligned(model, file1)
        elapsed += time.time() - start
        cosine = np.clip(np.dot(x0, x1), -1.0, 1.0)
        theta = math.degrees(math.acos(cosine))
        angles.append('{} {}\n'.format(theta, is_same))

    print('elapsed: {} ms'.format(elapsed / (len(pairs) * 2) * 1000))
    with open(angles_file, 'w') as file:
        file.writelines(angles)


def visualize(threshold):
    with open(angles_file) as file:
        lines = file.readlines()

    ones = []
    zeros = []

    for line in lines:
        tokens = line.split()
        angle = float(tokens[0])
        type = int(tokens[1])
        if type == 1:
            ones.append(angle)
        else:
            zeros.append(angle)

    bins = np.linspace(0, 180, 181)

    plt.hist(zeros, bins, density=True, alpha=0.5, label='0', facecolor='red')
    plt.hist(ones, bins, density=True, alpha=0.5, label='1', facecolor='blue')

    mu_0 = np.mean(zeros)
    sigma_0 = np.std(zeros)
    y_0 = scipy.stats.norm.pdf(bins, mu_0, sigma_0)
    plt.plot(bins, y_0, 'r--')
    mu_1 = np.mean(ones)
    sigma_1 = np.std(ones)
    y_1 = scipy.stats.norm.pdf(bins, mu_1, sigma_1)
    plt.plot(bins, y_1, 'b--')
    plt.xlabel('theta')
    plt.ylabel('theta j Distribution')
    plt.title(
        r'Histogram : mu_0={:.4f},sigma_0={:.4f}, mu_1={:.4f},sigma_1={:.4f}'.format(mu_0, sigma_0, mu_1, sigma_1))

    print('threshold: ' + str(threshold))
    print('mu_0: ' + str(mu_0))
    print('sigma_0: ' + str(sigma_0))
    print('mu_1: ' + str(mu_1))
    print('sigma_1: ' + str(sigma_1))

    plt.legend(loc='upper right')
    plt.plot([threshold, threshold], [0, 0.05], 'k-', lw=2)
    ensure_folder('images')
    plt.savefig('images/theta_dist.png')
    # plt.show()


def accuracy(threshold):
    with open(angles_file) as file:
        lines = file.readlines()

    wrong = 0
    for line in lines:
        tokens = line.split()
        angle = float(tokens[0])
        type = int(tokens[1])
        if type == 1:
            if angle > threshold:
                wrong += 1
        else:
            if angle <= threshold:
                wrong += 1

    accuracy = 1 - wrong / len(lines)
    return accuracy


def show_bboxes(folder):
    with open(lfw_pickle, 'rb') as file:
        data = pickle.load(file)

    samples = data['samples']
    for sample in tqdm(samples):
        full_path = sample['full_path']
        bounding_boxes = sample['bounding_boxes']
        landmarks = sample['landmarks']
        img = cv.imread(full_path)
        img = draw_bboxes(img, bounding_boxes, landmarks)
        filename = os.path.basename(full_path)
        filename = os.path.join(folder, filename)
        cv.imwrite(filename, img)


def error_analysis(threshold):
    with open(angles_file) as file:
        angle_lines = file.readlines()

    fp = []
    fn = []
    for i, line in enumerate(angle_lines):
        tokens = line.split()
        angle = float(tokens[0])
        type = int(tokens[1])
        if angle <= threshold and type == 0:
            fp.append(i)
        if angle > threshold and type == 1:
            fn.append(i)

    print('len(fp): ' + str(len(fp)))
    print('len(fn): ' + str(len(fn)))

    num_fp = len(fp)
    num_fn = len(fn)

    filename = 'data/lfw_test_pair.txt'
    with open(filename, 'r') as file:
        pair_lines = file.readlines()

    for i in range(num_fp):
        fp_id = fp[i]
        fp_line = pair_lines[fp_id]
        tokens = fp_line.split()
        file0 = tokens[0]
        copy_file(file0, '{}_fp_0.jpg'.format(i))
        save_aligned(file0, '{}_fp_0_aligned.jpg'.format(i))
        file1 = tokens[1]
        copy_file(file1, '{}_fp_1.jpg'.format(i))
        save_aligned(file1, '{}_fp_1_aligned.jpg'.format(i))

    for i in range(num_fn):
        fn_id = fn[i]
        fn_line = pair_lines[fn_id]
        tokens = fn_line.split()
        file0 = tokens[0]
        copy_file(file0, '{}_fn_0.jpg'.format(i))
        save_aligned(file0, '{}_fn_0_aligned.jpg'.format(i))
        file1 = tokens[1]
        copy_file(file1, '{}_fn_1.jpg'.format(i))
        save_aligned(file1, '{}_fn_1_aligned.jpg'.format(i))


def save_aligned(old_fn, new_fn):
    old_fn = os.path.join('data/lfw_funneled', old_fn)
    is_valid, bounding_boxes, landmarks = get_central_face_attributes(old_fn)
    img = align_face(old_fn, landmarks)
    new_fn = os.path.join('images', new_fn)
    cv.imwrite(new_fn, img)


def copy_file(old, new):
    old_fn = os.path.join('data/lfw_funneled', old)
    img = cv.imread(old_fn)
    bounding_boxes, landmarks = get_all_face_attributes(old_fn)
    draw_bboxes(img, bounding_boxes, landmarks)
    cv.resize(img, (224, 224))
    new_fn = os.path.join('images', new)
    cv.imwrite(new_fn, img)


def get_threshold():
    with open(angles_file, 'r') as file:
        lines = file.readlines()

    data = []

    for line in lines:
        tokens = line.split()
        angle = float(tokens[0])
        type = int(tokens[1])
        data.append({'angle': angle, 'type': type})

    min_error = 6000
    min_threshold = 0

    for d in data:
        threshold = d['angle']
        type1 = len([s for s in data if s['angle'] <= threshold and s['type'] == 0])
        type2 = len([s for s in data if s['angle'] > threshold and s['type'] == 1])
        num_errors = type1 + type2
        if num_errors < min_error:
            min_error = num_errors
            min_threshold = threshold

    # print(min_error, min_threshold)
    return min_threshold


def lfw_test(model):
    if os.path.isdir(lfw_extracted_dir):
        print('Using pre-aligned LFW pairs from {}'.format(lfw_extracted_dir))
        evaluate_pre_aligned(model)
    else:
        filename = 'data/lfw-funneled.tgz'
        if not os.path.isdir('data/lfw_funneled'):
            print('Extracting {}...'.format(filename))
            extract(filename)

        # Detection/alignment of all 13,233 LFW images only needs to happen
        # once; upstream had this guard commented out, so every epoch of
        # training re-ran RetinaFace over the whole LFW set.
        if not os.path.isfile(lfw_pickle):
            print('Processing {}...'.format(lfw_pickle))
            process()
        else:
            print('Using cached {}'.format(lfw_pickle))

        print('Evaluating {}...'.format(angles_file))
        evaluate(model)

    print('Calculating threshold...')

    # threshold = 70.36
    thres = get_threshold()
    print('Calculating accuracy...')
    acc = accuracy(thres)
    print('Accuracy: {}%, threshold: {}'.format(acc * 100, thres))
    return acc, thres


if __name__ == "__main__":
    from facenet_utils import load_model_from_checkpoint
    model = load_model_from_checkpoint('BEST_checkpoint.tar', device)

    # scripted_model_file = 'pretrained_model/mobilefacenet_scripted.pt'
    # model = torch.jit.load(scripted_model_file)
    # model = model.to(device)
    # model.eval()

    acc, threshold = lfw_test(model)

    print('Visualizing {}...'.format(angles_file))
    visualize(threshold)

    print('error analysis...')
    error_analysis(threshold)
