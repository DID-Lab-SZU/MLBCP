"""Prepare reczoo/Frappe_x1 for the MLBCP FrappeLoader.

Input is the data/frappe/raw directory containing train.csv, valid.csv,
and test.csv. The source splits are pooled and resplit
according to MLBCP; source split names are not retained.
"""

import argparse
import csv
import json
import math
import pickle
import random
from collections import Counter
from pathlib import Path

SOURCE_FILES = ('train.csv', 'valid.csv', 'test.csv')


def read_source(source, label_col, user_col, item_col):
    """Read the three source splits; infer original features from CSV headers."""
    rows = []
    feature_columns = None

    def append_rows(reader, basename):
        nonlocal feature_columns
        columns = reader.fieldnames or []
        required = {label_col, user_col, item_col}
        if len(columns) != len(set(columns)) or not required.issubset(columns):
            raise ValueError(f'Invalid columns in {basename}: {columns}')
        features = tuple(name for name in columns if name != label_col)
        if feature_columns is None:
            feature_columns = features
        elif features != feature_columns:
            raise ValueError(f'Feature columns differ in {basename}')
        rows.extend(reader)

    if not source.is_dir():
        raise ValueError(f'Dataset directory does not exist: {source}')
    for basename in SOURCE_FILES:
        path = source / basename
        if not path.is_file():
            raise ValueError(f'Missing dataset file: {path}')
        with path.open(newline='', encoding='utf-8-sig') as stream:
            append_rows(csv.DictReader(stream), basename)
    return rows, feature_columns


def popularity_groups(entities, train_ids):
    """Rank training frequencies; assign top 20%, next 30%, rest 50%."""
    counts = Counter(train_ids)
    ranked = sorted(entities, key=lambda entity: (-counts[entity], entity))
    high = math.floor(0.2 * len(ranked))
    medium = math.floor(0.5 * len(ranked))
    return {entity: 0 if i < high else 1 if i < medium else 2
            for i, entity in enumerate(ranked)}


def intervention_sample(item_ids, fraction, cap, rng):
    """Random fixed-size inverse-frequency sample with inclusion cap."""
    n = len(item_ids)
    k = round(fraction * n)
    if not k:
        return set()
    frequencies = Counter(item_ids)
    inverse = [1.0 / frequencies[item] for item in item_ids]
    low, high = 0.0, k * max(frequencies.values())
    for _ in range(80):
        scale = (low + high) / 2
        mass = math.fsum(min(cap, scale * weight) for weight in inverse)
        if mass < k:
            low = scale
        else:
            high = scale
    probabilities = [min(cap, high * weight) for weight in inverse]



    selected = {i for i, p in enumerate(probabilities) if p >= 1 - 1e-10}
    active = [i for i, p in enumerate(probabilities) if 1e-10 < p < 1 - 1e-10]
    while len(active) >= 2:
        i = active.pop()
        j = active.pop()
        total = probabilities[i] + probabilities[j]
        if total <= 1:
            if rng.random() < probabilities[i] / total:
                probabilities[i], probabilities[j] = total, 0.0
            else:
                probabilities[i], probabilities[j] = 0.0, total
        else:
            if rng.random() < (1 - probabilities[j]) / (2 - total):
                probabilities[i], probabilities[j] = 1.0, total - 1
            else:
                probabilities[i], probabilities[j] = total - 1, 1.0
        for index in (i, j):
            p = probabilities[index]
            if p >= 1 - 1e-10:
                selected.add(index)
            elif p > 1e-10:
                active.append(index)
    if active and probabilities[active[0]] >= 0.5:
        selected.add(active[0])
    if len(selected) != k:
        raise RuntimeError(f'Random intervention sampling returned {len(selected)} rows; expected {k}')
    return selected


def ensure_train_coverage(rows, train_normal, train_intervened, val, test,
                          user_col, item_col, rng):
    """Swap within normal/intervened strata until train covers all eval IDs."""
    train_users = Counter(rows[i][user_col] for i in train_normal + train_intervened)
    train_items = Counter(rows[i][item_col] for i in train_normal + train_intervened)
    for evaluation, training in ((val, train_normal), (test, train_intervened)):
        candidate_positions = list(range(len(training)))
        rng.shuffle(candidate_positions)
        for position, source_index in enumerate(evaluation):
            source = rows[source_index]
            if train_users[source[user_col]] and train_items[source[item_col]]:
                continue
            for candidate_position in candidate_positions:
                candidate_index = training[candidate_position]
                candidate = rows[candidate_index]
                if train_users[candidate[user_col]] > 1 and train_items[candidate[item_col]] > 1:
                    training[candidate_position] = source_index
                    evaluation[position] = candidate_index
                    train_users[candidate[user_col]] -= 1
                    train_items[candidate[item_col]] -= 1
                    train_users[source[user_col]] += 1
                    train_items[source[item_col]] += 1
                    break
            else:
                raise ValueError('Cannot ensure train user/item coverage while preserving split sizes')
    for index in val + test:
        if not train_users[rows[index][user_col]] or not train_items[rows[index][item_col]]:
            raise AssertionError('Evaluation user or item is absent from training')


def entropy(item_ids):
    counts = Counter(item_ids)
    n = len(item_ids)
    return -sum((count / n) * math.log(count / n) for count in counts.values()) if n else 0.0


def prepare(source, output_dir, seed, cap, label_col, user_col, item_col):
    import tensorflow as tf

    rows, features = read_source(source, label_col, user_col, item_col)
    if not rows:
        raise ValueError('Input CSV is empty')
    if any(row[label_col] not in ('0', '1') for row in rows):
        raise ValueError('The label column must contain only 0 and 1')

    rng = random.Random(seed)
    intervened = intervention_sample([row[item_col] for row in rows], 0.4, cap, rng)
    normal = [i for i in range(len(rows)) if i not in intervened]
    intervention = sorted(intervened)
    rng.shuffle(normal)
    rng.shuffle(intervention)
    normal_train_end = round(5 * len(normal) / 6)
    intervention_train_end = round(len(intervention) / 2)
    train_normal = normal[:normal_train_end]
    train_intervened = intervention[:intervention_train_end]
    val = normal[normal_train_end:]
    test = intervention[intervention_train_end:]
    ensure_train_coverage(rows, train_normal, train_intervened, val, test,
                          user_col, item_col, rng)
    split = {'train': train_normal + train_intervened, 'val': val, 'test': test}
    rng.shuffle(split['train'])

    train_rows = [rows[i] for i in split['train']]
    users = sorted({row[user_col] for row in rows})
    items = sorted({row[item_col] for row in rows})
    user_groups = popularity_groups(users, (row[user_col] for row in train_rows))
    item_groups = popularity_groups(items, (row[item_col] for row in train_rows))
    user_index = {value: i for i, value in enumerate(users)}
    item_index = {value: i for i, value in enumerate(items)}



    vocabularies = []
    cardinalities = []
    for name in features:
        values = sorted({row[name] for row in train_rows})
        vocabularies.append({value: i + 1 for i, value in enumerate(values)})
        cardinalities.append(len(values) + 1)
    cardinalities += [3, 3]
    offsets = [0]
    for cardinality in cardinalities[:-1]:
        offsets.append(offsets[-1] + cardinality)

    def int_feature(values):
        return tf.train.Feature(int64_list=tf.train.Int64List(value=values))

    def float_feature(value):
        return tf.train.Feature(float_list=tf.train.FloatList(value=[float(value)]))

    record_dir = output_dir / 'tfrecord2'
    stats_dir = output_dir / 'stats2'
    record_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)
    for part, indices in split.items():
        with tf.io.TFRecordWriter(str(record_dir / f'{part}.tfrecord')) as writer:
            for i in indices:
                row = rows[i]
                encoded = [offsets[j] + vocabularies[j].get(row[name], 0)
                           for j, name in enumerate(features)]
                popularity_start = len(features)
                encoded += [offsets[popularity_start] + user_groups[row[user_col]],
                            offsets[popularity_start + 1] + item_groups[row[item_col]]]
                example = tf.train.Example(features=tf.train.Features(feature={
                    'feature': int_feature(encoded),
                    'user_id': float_feature(user_index[row[user_col]]),
                    'item_id': float_feature(item_index[row[item_col]]),
                    'label': float_feature(row[label_col]),
                }))
                writer.write(example.SerializeToString())

    with (stats_dir / 'defaults.pkl').open('wb') as stream:
        pickle.dump({str(i): size - 1 for i, size in enumerate(cardinalities)}, stream)
    report = {
        'seed': seed, 'source_rows': len(rows), 'split_counts': {key: len(value) for key, value in split.items()},
        'intervention_probability_cap': cap,
        'sampling': 'randomized pivotal, inverse item sample frequency',
        'train_user_item_coverage': True,
        'train_item_entropy': entropy([rows[i][item_col] for i in split['train']]),
        'test_item_entropy': entropy([rows[i][item_col] for i in split['test']]),
        'feature_columns': features, 'feature_cardinalities': cardinalities,
        'popularity_group_order': ['high', 'medium', 'low'],
    }
    (output_dir / 'preprocessing.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('data/raw'),
                        help='Directory containing train.csv, valid.csv, and test.csv')
    parser.add_argument('--output-dir', type=Path, default=Path('data/'))
    parser.add_argument('--label-col', default='label')
    parser.add_argument('--user-col', default='user')
    parser.add_argument('--item-col', default='item')
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--probability-cap', type=float, default=0.9)
    args = parser.parse_args()
    prepare(args.input_dir, args.output_dir, args.seed, args.probability_cap,
            args.label_col, args.user_col, args.item_col)


if __name__ == '__main__':
    main()
