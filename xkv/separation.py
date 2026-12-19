"""Answer-level margin ranking with fixed question and receiver context."""
import torch


def swap_evidence(row, donor):
    if row['id'] == donor['id'] or row['sender'] == donor['sender']:
        raise ValueError('Negative must provide different sender evidence')
    return {**row, 'sender': donor['sender']}


def objective(positive, negative, margin, weight):
    if margin <= 0 or weight <= 0:
        raise ValueError('Expected positive margin and separation weight')
    hinge = torch.relu(margin + positive - negative)
    return positive + weight * hinge, hinge


def backward_batch(net, train, indices, cfg):
    if len(indices) < 2:
        raise ValueError('Cannot construct a negative for a singleton batch')
    stats = []
    for i, idx in enumerate(indices):
        row, answer = train[idx]
        neg = swap_evidence(row, train[indices[i-1]][0])
        target, last = net.prefill(row, 'receiver')
        source, _ = net.prefill(row, 'sender')
        positive = net.answer_ce(source, target, last, answer)
        other, _ = net.prefill(neg, 'sender')
        negative = net.answer_ce(other, target, last, answer)
        loss, hinge = objective(positive, negative, cfg['margin'], cfg['weight'])
        (loss / len(indices)).backward()
        stats.append(torch.stack([loss.detach(), positive.detach(), negative.detach(),
                                  hinge.detach(), (hinge.detach() > 0).float()]))
        del source, other, target, positive, negative, loss, hinge
    means = torch.stack(stats).mean(0).tolist()
    return means[0], dict(zip(('matched_ce', 'swapped_ce', 'hinge', 'active_fraction'), means[1:]))
