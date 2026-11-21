import signal
from copy import deepcopy
from json import dump
from pathlib import Path
from types import NoneType

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, SWALR
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from numpy import inf


def eagle_trainer(data, labels, model, optimizer,
                  scheduler=None,
                  swa = 0,
                  train_size=0.7,
                  random_state=42,
                  loss_fn=nn.MSELoss(),
                  n_epochs=10000,
                  batch_size=None,
                  eval_batch_size=None,
                  decay=0.0,
                  tolerance=1.0,
                  early_stopping: EarlyStopping | NoneType = None,
                  callbacks:list[Callback] = [],
                  device = 'cuda',
                  verbose=True,
                  context_str=''
                  ):

    stop_training = False

    def signal_handler(_, frame):
        frame.f_locals['stop_training'] = True
    signal.signal(signal.SIGINT, signal_handler)

    for callback in callbacks:
        callback.set_context(locals())

    # train-validation split for validation during training
    x_train, x_validation, y_train, y_validation = train_test_split(data, labels,
                                                                    train_size=train_size,
                                                                    shuffle=True,
                                                                    random_state=random_state)

    model, loss_fn = model.to(device), loss_fn.to(device)
    model.eval()

    if 0 < swa < 1:
        swa_model = AveragedModel(model)
        # swa_scheduler = SWALR(optimizer, swa_lr=0.005)
        if swa < 1:
            swa_epoch_start =  (1-swa)*n_epochs
        else:
            swa_epoch_start = swa
    else:
        swa_model = model
        swa_epoch_start = n_epochs


    if batch_size is None:
        batch_size = len(x_train)  # size of each batch
    elif batch_size < 1:
        batch_size = int(round(batch_size*len(x_train)))
    batch_start = range(0, len(x_train), batch_size)

    if eval_batch_size is None:
        eval_batch_size = batch_size
    elif eval_batch_size < 1:
        eval_batch_size = int(round(eval_batch_size*len(x_validation)))
    eval_batch_start = range(0, len(x_validation), eval_batch_size)

    # Hold the best model
    best_loss = inf
    best_weights = deepcopy(model.state_dict())
    history = []

    loss_name = loss_fn.__class__.__name__[:-4]
    n_epochs_digits = len(str(n_epochs))

    if tolerance <= 1:
        tolerance = tolerance*n_epochs
    fail_counter = 0.0
    if early_stopping is not None:
        early_stopping.set_context(locals())


    for callback in callbacks:
        callback.on_train_start()

    for epoch in range(n_epochs):
        if stop_training:
            break

        for callback in callbacks:
            callback.on_epoch_start()

        model.train()
        bar = tqdm(total=len(batch_start), unit="batch", mininterval=0, disable=(not verbose), leave=True, dynamic_ncols=True)
        bar.set_description(f"{context_str} Epoch {epoch:{n_epochs_digits}}")
        for start in batch_start:
            if stop_training:
                break

            for callback in callbacks:
                callback.on_batch_start()

            # take a batch
            x_batch = x_train[start:start+batch_size].to(device)
            y_batch = y_train[start:start+batch_size].to(device)
            # forward pass
            y_pred = model(x_batch)
            loss = loss_fn(y_pred, y_batch)
            # backward pass
            optimizer.zero_grad()
            loss.backward()
            # update weights
            optimizer.step()
            # print progress
            bar.set_postfix_str(f'Training {loss_name}: {loss.item():.4g}')
            bar.update()

            for callback in callbacks:
                callback.on_batch_end()

        # evaluate accuracy at end of each epoch
        bar.refresh()

        model.eval()

        if stop_training:
            break

        # Evaluation on validation set
        bar.reset()
        n_eval_batch = len(eval_batch_start)
        bar.total = n_eval_batch
        with torch.inference_mode():
            y_pred = torch.Tensor([]).to(device)
            for start in eval_batch_start:
                prediction = model(x_validation[start:start+eval_batch_size].to(device))
                y_pred = torch.cat((y_pred, prediction))
                batch_loss = loss_fn(prediction, y_validation[start:start + eval_batch_size].to(device)).item()

                bar.set_postfix_str(f'Validation {loss_name}: {batch_loss:.4g}')
                bar.update()
            # TODO add support for validation metrics
            y_pred, y_validation = y_pred.to('cpu').detach(), y_validation.to('cpu').detach()
            loss = loss_fn(y_pred, y_validation).item()
            history.append(loss)

            bar.set_postfix_str(f'Validation {loss_name}: {loss:.4g}')

        # Handle SWA and Scheduler
        if epoch > swa_epoch_start:
            swa_model.update_parameters(model)
            # swa_scheduler.step()
        else:
            if scheduler is not None:
                scheduler.step(metrics=loss)

        # Save best weights
        if loss < best_loss:
            best_loss = loss
            best_weights = deepcopy(model.state_dict())
            bar.set_postfix_str(bar.postfix + '  *****')

        # Old early stopping (Deprecated) TO BE REMOVED
        if loss < best_loss:
            fail_counter *= decay
        elif (fail_counter := fail_counter + 1.0) > tolerance:
            bar.update(0)
            bar.close()
            break

        # New early stopping
        if early_stopping is not None and early_stopping():
            bar.update(0)
            bar.close()
            break

        bar.update(0)
        bar.close()

        for callback in callbacks:
            callback.on_epoch_end()

    if swa == 0:
        model.load_state_dict(best_weights)

    for callback in callbacks:
        callback.on_train_end()

    return swa_model, history


def eagle_feeder(parse_fn, *data, verbose=True, message='Parsing data', output_type=torch.Tensor):
    assert all([len(column) == len(data[0]) for column in data])
    n_rows = len(data[0])
    x, y = [[]]*n_rows, [[]]*n_rows
    with tqdm(range(n_rows), unit="TestCase", mininterval=0, disable=(not verbose)) as bar:
        bar.set_description(message)
        for i in bar:
            x[i], y[i] = parse_fn(*[d[i] for d in data])

    x, y = np.array(x, dtype=np.float32), np.array(y, dtype=np.float32)
    if output_type == torch.Tensor:
        x, y = torch.from_numpy(x), torch.from_numpy(y)
    elif output_type is not None:
        x, y = output_type(x), output_type(y)

    return x, y


def eagle_tester(model, parse_fn, *data, y_parse_fn=None, batch_size=None, verbose=True, **metrics):

    if parse_fn is not None:
        x_test, y_test = eagle_feeder(parse_fn, *data, verbose=verbose)
    else:
        x_test, y_test = data
    y_test = y_test.to('cuda')

    model.eval()

    if batch_size is None:
        batch_size = len(x_test)
    elif batch_size < 1:
        batch_size *= int(round(batch_size*len(x_test)))

    batch_start = range(0, len(x_test), batch_size)

    y_pred = torch.Tensor([]).to('cuda')
    with torch.inference_mode():
        for start in batch_start:
            batch = x_test[start:start+batch_size].to('cuda')
            prediction = model(batch)
            y_pred = torch.cat((y_pred, prediction))

    y_pred, y_test = y_pred.detach(), y_test.detach()

    if y_parse_fn is not None:
        y_pred, y_test = y_parse_fn(y_pred, y_test)

    return {name: metric(y_pred, y_test) for name, metric in metrics.items()}, y_pred


def eagle_nester(path, model, model_number='', history=None, stats=None, test_set=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    torch.save(model, str(path)+'/model'+model_number+'.pt')
    if history is not None:
        with open(str(path)+'/model-history'+model_number+'.json', 'w') as f:
            dump(history, f)
    if test_set is not None:
        with open(str(path)+'/test_set'+model_number+'.json', 'w') as f:
            dump(test_set, f)
    if stats is not None:
        with open(str(path)+'/stats.csv', 'a') as fp:
            fp.write(','.join([str(s) for s in stats]) + '\n')

def export_to_onnx(model, input_dims, filename):
    model = model.to('cpu')
    model.eval()
    onnx_program = torch.onnx.export(model, (torch.randn(*input_dims),))
    onnx_program.save(filename)

class Callback:
    def __init__(self):
        self.context = {}

    def set_context(self, context):
        self.context = context
        return self
    def on_batch_start(self):
        pass
    def on_batch_end(self):
        pass
    def on_epoch_start(self):
        pass
    def on_epoch_end(self):
        pass
    def on_train_start(self):
        pass
    def on_train_end(self):
        pass

class EarlyStopping(Callback):
    def __init__(self):
        super().__init__()

    def on_epoch_end(self):
        if self():
            self.context['stop_training'] = True

    def __call__(self) -> bool:
        return False

class DecayEarlyStopping(EarlyStopping):

    def __init__(self, tolerance, decay):
        super(DecayEarlyStopping, self).__init__()
        self.tolerance = tolerance
        self.decay = decay
        self.fail_counter = 0.0
        self.best_loss = float('inf')

    def __call__(self) -> bool:
        history = self.context['history']
        if history is None:
            return False
        if history[-1] < self.best_loss:
            self.best_loss = history[-1]
            self.fail_counter *= self.decay
            return False
        else:
            self.fail_counter += 1.0
            if self.fail_counter <= self.tolerance:
                return False
        return True

class PlateauEarlyStopping(EarlyStopping):
    def __init__(self, max_slope, max_ratio, epoch_span):
        super(PlateauEarlyStopping, self).__init__()
        self.max_slope = max_slope
        self.max_ratio = max_ratio
        self.epoch_span = epoch_span
        self.best_loss = float('inf')
        self.history = []

    def __call__(self) -> bool:
        last_loss = self.context['history'][-1]
        if last_loss < self.best_loss:
            self.best_loss = last_loss
        self.history.append(self.best_loss)
        if len(self.history) >= self.epoch_span:
            if (self.history[-1] / self.history[-self.epoch_span] > self.max_ratio
                or
                (self.history[-1] - self.history[-self.epoch_span]) / self.epoch_span > self.max_slope):
                return True

        return False

class AveragedPlateauEarlyStopping(PlateauEarlyStopping):
    def __init__(self, max_slope, max_ratio, epoch_span, neighbourhood):
        if not (0 < neighbourhood < epoch_span):
            raise ValueError('Invalid values: neighbourhood must be strictly between 0 and epoch_span')
        super(AveragedPlateauEarlyStopping, self).__init__(max_slope, max_ratio, epoch_span)
        self.neighbourhood = neighbourhood

    def __call__(self) -> bool:
        last_loss = self.context['history'][-1]
        if last_loss < self.best_loss:
            self.best_loss = last_loss
        self.history.append(self.best_loss)
        if len(self.history) >= self.epoch_span+self.neighbourhood:
            slopes = [(self.history[-1]-self.history[i])/-i for i in
                      range(-self.epoch_span-self.neighbourhood, -self.epoch_span+self.neighbourhood+1)]
            ratios = [(self.history[-1]/self.history[i])for i in
                      range(-self.epoch_span-self.neighbourhood, -self.epoch_span+self.neighbourhood+1)]
            if np.mean(ratios) > self.max_ratio or np.mean(slopes) > self.max_slope:
                return True

        return False