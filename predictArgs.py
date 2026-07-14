import os
import argparse
import hashlib
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from test import predict_location, get_ensemble_weight, generate_inpaint_mask
from dataset import Shuttlecock_Trajectory_Dataset, Video_IterableDataset, ChunkedVideoWindowDataset
from utils.general import *
import cv2

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def save_torchscript_model(model, model_name, save_dir, example_input):
    """Save the model as a TorchScript module using tracing."""
    traced_model = torch.jit.trace(model, example_input)
    torchscript_path = os.path.join(save_dir, f"{model_name}_torchscript.pt")
    traced_model.save(torchscript_path)
    print(f"TorchScript model saved to {torchscript_path}")
    return torchscript_path

def load_torchscript_model(model_path):
    """Load a TorchScript module."""
    return torch.jit.load(model_path, map_location=DEVICE).eval().to(DEVICE)

def predict(indices, y_pred=None, c_pred=None, img_scaler=(1, 1)):
    """ Predict coordinates from heatmap or inpainted coordinates.

        Args:
            indices (torch.Tensor): indices of input sequence with shape (N, L, 2)
            y_pred (torch.Tensor, optional): predicted heatmap sequence with shape (N, L, H, W)
            c_pred (torch.Tensor, optional): predicted inpainted coordinates sequence with shape (N, L, 2)
            img_scaler (Tuple): image scaler (w_scaler, h_scaler)

        Returns:
            pred_dict (Dict): dictionary of predicted coordinates
                Format: {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}
    """

    pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}

    batch_size, seq_len = indices.shape[0], indices.shape[1]
    indices = indices.detach().cpu().numpy()if torch.is_tensor(indices) else indices.numpy()

    # Transform input for heatmap prediction
    if y_pred is not None:
        y_pred = y_pred.detach().cpu().numpy() if torch.is_tensor(y_pred) else np.asarray(y_pred)
        peak_values = y_pred.reshape(*y_pred.shape[:2], -1).max(axis=2)
        pred_dict['PeakValue'] = []
        y_pred = y_pred > 0.5
        y_pred = to_img_format(y_pred) # (N, L, H, W)

    # Transform input for coordinate prediction
    if c_pred is not None:
        c_pred = c_pred.detach().cpu().numpy() if torch.is_tensor(c_pred) else c_pred

    prev_f_i = -1
    for n in range(batch_size):
        for f in range(seq_len):
            f_i = indices[n][f][1]
            if f_i != prev_f_i:
                if c_pred is not None:
                    # Predict from coordinate
                    c_p = c_pred[n][f]
                    cx_pred, cy_pred = int(c_p[0] * WIDTH * img_scaler[0]), int(c_p[1] * HEIGHT* img_scaler[1])
                elif y_pred is not None:
                    # Predict from heatmap
                    y_p = y_pred[n][f]
                    bbox_pred = predict_location(to_img(y_p))
                    cx_pred, cy_pred = int(bbox_pred[0]+bbox_pred[2]/2), int(bbox_pred[1]+bbox_pred[3]/2)
                    cx_pred, cy_pred = int(cx_pred*img_scaler[0]), int(cy_pred*img_scaler[1])
                else:
                    raise ValueError('Invalid input')
                vis_pred = 0 if cx_pred == 0 and cy_pred == 0 else 1
                pred_dict['Frame'].append(int(f_i))
                pred_dict['X'].append(cx_pred)
                pred_dict['Y'].append(cy_pred)
                pred_dict['Visibility'].append(vis_pred)
                if y_pred is not None:
                    pred_dict['PeakValue'].append(float(peak_values[n][f]))
                prev_f_i = f_i
            else:
                break

    return pred_dict


def _extend_prediction_dict(target, source):
    for key, values in source.items():
        if key not in target:
            target[key] = []
        target[key].extend(values)

def _resolve_num_workers(num_workers):
    if num_workers is not None:
        return num_workers
    cpu_count = os.cpu_count() or 1
    return min(8, max(0, cpu_count // 2))

def _pin_memory_enabled(pin_memory):
    return bool(pin_memory and DEVICE.type == 'cuda')

def _sha256_file(path, role):
    if not path or not os.path.isfile(path):
        raise ValueError(f'{role} must be an existing file for candidate provenance: {path!r}')
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def _load_candidate_api():
    """Load BaddieVision's candidate API only when candidate export is requested."""
    try:
        from src.single_video.shuttle import ShuttleCandidateCollector, tracknet_candidate_frame_range
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            'candidate export requires running TrackNetV3 inside the BaddieVision checkout '
            'with the BaddieVision repository root on PYTHONPATH'
        ) from exc
    return ShuttleCandidateCollector, tracknet_candidate_frame_range

def _collect_candidate_heatmaps(collector, indices, heatmaps):
    if collector is None:
        return
    indices = indices.detach().cpu().numpy() if torch.is_tensor(indices) else np.asarray(indices)
    heatmaps = heatmaps.detach().cpu().numpy() if torch.is_tensor(heatmaps) else np.asarray(heatmaps)
    if indices.shape[:2] != heatmaps.shape[:2]:
        raise ValueError(
            f'candidate indices/heatmaps shape mismatch: {indices.shape} != {heatmaps.shape}'
        )
    for batch_i in range(indices.shape[0]):
        for sequence_i in range(indices.shape[1]):
            collector.add(int(indices[batch_i, sequence_i, 1]), heatmaps[batch_i, sequence_i])

def _to_device_float(x, normalize=False):
    x = x.to(DEVICE, dtype=torch.float32, non_blocking=DEVICE.type == 'cuda')
    if normalize:
        x = x.div(255.)
    return x

def _run_tracknet_overlap_prediction(
    video_file,
    tracknet,
    seq_len,
    bg_mode,
    batch_size,
    eval_mode,
    img_scaler,
    video_range,
    max_sample_num,
    chunk_size_frames,
    pin_memory,
    candidate_collector=None,
):
    dataset = ChunkedVideoWindowDataset(
        video_file,
        seq_len=seq_len,
        bg_mode=bg_mode,
        max_sample_num=max_sample_num,
        video_range=video_range,
        chunk_size_frames=chunk_size_frames,
    )
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=_pin_memory_enabled(pin_memory),
    )
    video_len = dataset.video_len
    print(f'Video length: {video_len}')

    pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[], 'PeakValue':[]}
    num_sample, sample_count = len(dataset), 0
    if num_sample == 0:
        return pred_dict, dataset, data_loader

    buffer_size = seq_len - 1
    batch_i = torch.arange(seq_len)
    frame_i = torch.arange(seq_len-1, -1, -1)
    y_pred_buffer = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
    weight = get_ensemble_weight(seq_len, eval_mode)

    for step, (i, x) in enumerate(tqdm(data_loader)):
        x = _to_device_float(x, normalize=True)
        b_size = i.shape[0]
        with torch.no_grad():
            y_pred = tracknet(x).detach().cpu()

        y_pred_buffer = torch.cat((y_pred_buffer, y_pred), dim=0)
        ensemble_i = []
        ensemble_y_pred = []

        for b in range(b_size):
            if sample_count < buffer_size:
                y_pred = y_pred_buffer[batch_i+b, frame_i].sum(0) / (sample_count+1)
            else:
                y_pred = (y_pred_buffer[batch_i+b, frame_i] * weight[:, None, None]).sum(0)

            ensemble_i.append(i[b][0])
            ensemble_y_pred.append(y_pred)
            sample_count += 1

            if sample_count == num_sample:
                y_zero_pad = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
                y_pred_buffer = torch.cat((y_pred_buffer, y_zero_pad), dim=0)

                for f in range(1, seq_len):
                    y_pred = y_pred_buffer[batch_i+b+f, frame_i].sum(0) / (seq_len-f)
                    ensemble_i.append(i[-1][f])
                    ensemble_y_pred.append(y_pred)

        ensemble_i = torch.stack(ensemble_i, dim=0).reshape(-1, 1, 2)
        ensemble_y_pred = torch.stack(ensemble_y_pred, dim=0).reshape(-1, 1, HEIGHT, WIDTH)
        _collect_candidate_heatmaps(candidate_collector, ensemble_i, ensemble_y_pred)
        tmp_pred = predict(ensemble_i, y_pred=ensemble_y_pred, img_scaler=img_scaler)
        _extend_prediction_dict(pred_dict, tmp_pred)
        y_pred_buffer = y_pred_buffer[-buffer_size:]

    return pred_dict, dataset, data_loader

def run_prediction(
    video_file,
    tracknet_file='',
    inpaintnet_file='',
    save_dir='pred_result',
    batch_size=16,
    eval_mode='weight',
    output_video=False,
    video_range=None,
    traj_len=8,
    large_video=False,
    max_sample_num=1800,
    reuse_models=None,
    optimized_inference=True,
    chunk_size_frames=4096,
    num_workers=None,
    pin_memory=True,
    candidate_output_path=None,
    candidate_thresholds=None,
    candidate_threshold=None,
):
    args = argparse.Namespace(
        video_file=video_file,
        tracknet_file=tracknet_file,
        inpaintnet_file=inpaintnet_file,
        batch_size=batch_size,
        eval_mode=eval_mode,
        video_range=video_range,
        save_dir=save_dir,
        output_video=output_video,
        traj_len=traj_len,
        large_video=large_video,
        max_sample_num=max_sample_num,
        optimized_inference=optimized_inference,
        chunk_size_frames=chunk_size_frames,
        num_workers=num_workers,
        pin_memory=pin_memory,
        candidate_output_path=candidate_output_path,
        candidate_thresholds=candidate_thresholds,
        candidate_threshold=candidate_threshold,
    )

    num_workers = _resolve_num_workers(args.num_workers)
    video_file = args.video_file
    video_name = video_file.split('/')[-1][:-4].lower()
    video_range = args.video_range if args.video_range else None
    large_video = args.large_video
    out_csv_file = os.path.join(args.save_dir, f'{video_name}_ball.csv')
    out_video_file = os.path.join(args.save_dir, f'{video_name}.mp4')

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    inpaintnet = None
    inpaintnet_seq_len = None
    if reuse_models:
        tracknet = reuse_models['tracknet']
        inpaintnet = reuse_models.get('inpaintnet')
        tracknet_seq_len = reuse_models['tracknet_seq_len']
        inpaintnet_seq_len = reuse_models.get('inpaintnet_seq_len')
        bg_mode = reuse_models['bg_mode']
    else:
        # Load TorchScript models if available
        tracknet_script_path = os.path.join(args.save_dir, "TrackNet_torchscript.pt")
        inpaintnet_script_path = os.path.join(args.save_dir, "InpaintNet_torchscript.pt")

        if os.path.exists(tracknet_script_path):
            tracknet = load_torchscript_model(tracknet_script_path)
        else:
            # Load and script TrackNet model
            tracknet_ckpt = torch.load(args.tracknet_file, map_location=DEVICE)
            tracknet_seq_len = tracknet_ckpt['param_dict']['seq_len']
            bg_mode = tracknet_ckpt['param_dict']['bg_mode']
            tracknet = get_model('TrackNet', tracknet_seq_len, bg_mode).to(DEVICE)
            tracknet.load_state_dict(tracknet_ckpt['model'])
            example_input = torch.randn(1, 27, 288, 512, device=DEVICE)  # Example input for TrackNet
            tracknet_script_path = save_torchscript_model(tracknet, "TrackNet", args.save_dir, example_input)

        if args.inpaintnet_file and os.path.exists(inpaintnet_script_path):
            inpaintnet = load_torchscript_model(inpaintnet_script_path)
        elif args.inpaintnet_file:
            # Load and script InpaintNet model
            inpaintnet_ckpt = torch.load(args.inpaintnet_file, map_location=DEVICE)
            inpaintnet_seq_len = inpaintnet_ckpt['param_dict']['seq_len']
            inpaintnet = get_model('InpaintNet').to(DEVICE)
            inpaintnet.load_state_dict(inpaintnet_ckpt['model'])
            example_input_x = torch.randn(1, 36, 2, device=DEVICE)  # Batch size = 1, Sequence length = 36, Channels = 2
            example_input_m = torch.randn(1, 36, 1, device=DEVICE)  # Batch size = 1, Sequence length = 36, Channels = 1
            example_inputs = (example_input_x, example_input_m)
            inpaintnet_script_path = save_torchscript_model(inpaintnet, "InpaintNet", args.save_dir, example_inputs)

    cap = cv2.VideoCapture(args.video_file)
    w, h = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    w_scaler, h_scaler = w / WIDTH, h / HEIGHT
    img_scaler = (w_scaler, h_scaler)

    tracknet_pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[], 'Inpaint_Mask':[],
                        'Img_scaler': (w_scaler, h_scaler), 'Img_shape': (w, h)}

    # Test on TrackNet
    tracknet.eval()
    seq_len = tracknet_seq_len
    candidate_collector = None
    if args.candidate_output_path:
        ShuttleCandidateCollector, tracknet_candidate_frame_range = _load_candidate_api()
        candidate_source_range = tracknet_candidate_frame_range(
            frame_count, seq_len, args.eval_mode
        )
        if reuse_models:
            inference_model_path = reuse_models.get('tracknet_model')
            checkpoint_path = reuse_models.get('tracknet_checkpoint')
        else:
            inference_model_path = tracknet_script_path
            checkpoint_path = args.tracknet_file
        collector_kwargs = dict(
            image_size=(w, h),
            heatmap_size=(HEIGHT, WIDTH),
            fps=fps,
            checkpoint_sha256=_sha256_file(checkpoint_path, 'TrackNet checkpoint'),
            inference_model_sha256=_sha256_file(inference_model_path, 'TrackNet inference model'),
            inference_model_artifact=os.path.basename(inference_model_path),
            tracknet_config={
                'sequence_length': seq_len,
                'background_mode': bg_mode,
                'preprocessing': {
                    'input_size': [WIDTH, HEIGHT],
                    'source_color_order': 'BGR',
                    'model_color_order': 'RGB',
                    'resize_interpolation': 'bilinear',
                    'value_range': [0.0, 1.0],
                    'optimized_inference': bool(args.optimized_inference),
                    'chunk_size_frames': int(args.chunk_size_frames),
                    'median_max_sample_num': int(args.max_sample_num),
                    'median_video_range_seconds': video_range,
                },
            },
            overlap_ensemble_mode=args.eval_mode,
            source_frame_range=candidate_source_range,
        )
        if args.candidate_threshold is not None:
            collector_kwargs['threshold'] = args.candidate_threshold
        elif args.candidate_thresholds is not None:
            collector_kwargs['thresholds'] = args.candidate_thresholds
        candidate_collector = ShuttleCandidateCollector(**collector_kwargs)
    if args.eval_mode == 'nonoverlap':
        # Create dataset with non-overlap sampling
        if large_video:
            dataset = Video_IterableDataset(video_file, seq_len=seq_len, sliding_step=seq_len, bg_mode=bg_mode,
                                            max_sample_num=args.max_sample_num, video_range=video_range)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
            print(f'Video length: {dataset.video_len}')
        else:
            # Sample all frames from video
            frame_list = generate_frames(args.video_file)
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=seq_len, data_mode='heatmap', bg_mode=bg_mode,
                                                 frame_arr=np.array(frame_list)[:, :, :, ::-1], padding=True)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)

        for step, (i, x) in enumerate(tqdm(data_loader)):
            x = _to_device_float(x)
            with torch.no_grad():
                y_pred = tracknet(x).detach().cpu()

            # Predict
            _collect_candidate_heatmaps(candidate_collector, i, y_pred)
            tmp_pred = predict(i, y_pred=y_pred, img_scaler=img_scaler)
            _extend_prediction_dict(tracknet_pred_dict, tmp_pred)
    elif args.optimized_inference:
        tmp_pred, dataset, data_loader = _run_tracknet_overlap_prediction(
            video_file=video_file,
            tracknet=tracknet,
            seq_len=seq_len,
            bg_mode=bg_mode,
            batch_size=args.batch_size,
            eval_mode=args.eval_mode,
            img_scaler=img_scaler,
            video_range=video_range,
            max_sample_num=args.max_sample_num,
            chunk_size_frames=args.chunk_size_frames,
            pin_memory=args.pin_memory,
            candidate_collector=candidate_collector,
        )
        _extend_prediction_dict(tracknet_pred_dict, tmp_pred)
    else:
        # Create dataset with overlap sampling for temporal ensemble
        if large_video:
            dataset = Video_IterableDataset(video_file, seq_len=seq_len, sliding_step=1, bg_mode=bg_mode,
                                            max_sample_num=args.max_sample_num, video_range=video_range)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
            video_len = dataset.video_len
            print(f'Video length: {video_len}')

        else:
            # Sample all frames from video
            frame_list = generate_frames(args.video_file)
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=1, data_mode='heatmap', bg_mode=bg_mode,
                                                 frame_arr=np.array(frame_list)[:, :, :, ::-1])
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
            video_len = len(frame_list)

        # Init prediction buffer params
        num_sample, sample_count = video_len-seq_len+1, 0
        buffer_size = seq_len - 1
        batch_i = torch.arange(seq_len) # [0, 1, 2, 3, 4, 5, 6, 7]
        frame_i = torch.arange(seq_len-1, -1, -1) # [7, 6, 5, 4, 3, 2, 1, 0]
        y_pred_buffer = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
        weight = get_ensemble_weight(seq_len, args.eval_mode)
        for step, (i, x) in enumerate(tqdm(data_loader)):
            x = _to_device_float(x)
            b_size, seq_len = i.shape[0], i.shape[1]
            with torch.no_grad():
                y_pred = tracknet(x).detach().cpu()

            y_pred_buffer = torch.cat((y_pred_buffer, y_pred), dim=0)
            ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
            ensemble_y_pred = torch.empty((0, 1, HEIGHT, WIDTH), dtype=torch.float32)

            for b in range(b_size):
                if sample_count < buffer_size:
                    # Imcomplete buffer
                    y_pred = y_pred_buffer[batch_i+b, frame_i].sum(0) / (sample_count+1)
                else:
                    # General case
                    y_pred = (y_pred_buffer[batch_i+b, frame_i] * weight[:, None, None]).sum(0)

                ensemble_i = torch.cat((ensemble_i, i[b][0].reshape(1, 1, 2)), dim=0)
                ensemble_y_pred = torch.cat((ensemble_y_pred, y_pred.reshape(1, 1, HEIGHT, WIDTH)), dim=0)
                sample_count += 1

                if sample_count == num_sample:
                    # Last batch
                    y_zero_pad = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
                    y_pred_buffer = torch.cat((y_pred_buffer, y_zero_pad), dim=0)

                    for f in range(1, seq_len):
                        # Last input sequence
                        y_pred = y_pred_buffer[batch_i+b+f, frame_i].sum(0) / (seq_len-f)
                        ensemble_i = torch.cat((ensemble_i, i[-1][f].reshape(1, 1, 2)), dim=0)
                        ensemble_y_pred = torch.cat((ensemble_y_pred, y_pred.reshape(1, 1, HEIGHT, WIDTH)), dim=0)

            # Predict
            _collect_candidate_heatmaps(candidate_collector, ensemble_i, ensemble_y_pred)
            tmp_pred = predict(ensemble_i, y_pred=ensemble_y_pred, img_scaler=img_scaler)
            _extend_prediction_dict(tracknet_pred_dict, tmp_pred)

            # Update buffer, keep last predictions for ensemble in next iteration
            y_pred_buffer = y_pred_buffer[-buffer_size:]

    #assert video_len == len(tracknet_pred_dict['Frame']), 'Prediction length mismatch'
    # Test on TrackNetV3 (TrackNet + InpaintNet)
    if inpaintnet is not None:
        inpaintnet.eval()
        seq_len = inpaintnet_seq_len
        tracknet_pred_dict['Inpaint_Mask'] = generate_inpaint_mask(tracknet_pred_dict, th_h=h*0.05)
        inpaint_pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}

        if args.eval_mode == 'nonoverlap':
            # Create dataset with non-overlap sampling
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=seq_len, data_mode='coordinate', pred_dict=tracknet_pred_dict, padding=True)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)

            for step, (i, coor_pred, inpaint_mask) in enumerate(tqdm(data_loader)):
                coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                with torch.no_grad():
                    coor_inpaint = inpaintnet(coor_pred.to(DEVICE), inpaint_mask.to(DEVICE)).detach().cpu()
                    coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1-inpaint_mask) # replace predicted coordinates with inpainted coordinates

                # Thresholding
                th_mask = ((coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH))
                coor_inpaint[th_mask] = 0.

                # Predict
                tmp_pred = predict(i, c_pred=coor_inpaint, img_scaler=img_scaler)
                _extend_prediction_dict(inpaint_pred_dict, tmp_pred)

        else:
            # Create dataset with overlap sampling for temporal ensemble
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=1, data_mode='coordinate', pred_dict=tracknet_pred_dict)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
            weight = get_ensemble_weight(seq_len, args.eval_mode)

            # Init buffer params
            num_sample, sample_count = len(dataset), 0
            buffer_size = seq_len - 1
            batch_i = torch.arange(seq_len) # [0, 1, 2, 3, 4, 5, 6, 7]
            frame_i = torch.arange(seq_len-1, -1, -1) # [7, 6, 5, 4, 3, 2, 1, 0]
            coor_inpaint_buffer = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)

            for step, (i, coor_pred, inpaint_mask) in enumerate(tqdm(data_loader)):
                coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                b_size = i.shape[0]
                with torch.no_grad():
                    coor_inpaint = inpaintnet(coor_pred.to(DEVICE), inpaint_mask.to(DEVICE)).detach().cpu()
                    coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1-inpaint_mask)

                # Thresholding
                th_mask = ((coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH))
                coor_inpaint[th_mask] = 0.

                coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_inpaint), dim=0)
                ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
                ensemble_coor_inpaint = torch.empty((0, 1, 2), dtype=torch.float32)

                for b in range(b_size):
                    if sample_count < buffer_size:
                        # Imcomplete buffer
                        coor_inpaint = coor_inpaint_buffer[batch_i+b, frame_i].sum(0)
                        coor_inpaint /= (sample_count+1)
                    else:
                        # General case
                        coor_inpaint = (coor_inpaint_buffer[batch_i+b, frame_i] * weight[:, None]).sum(0)

                    ensemble_i = torch.cat((ensemble_i, i[b][0].view(1, 1, 2)), dim=0)
                    ensemble_coor_inpaint = torch.cat((ensemble_coor_inpaint, coor_inpaint.view(1, 1, 2)), dim=0)
                    sample_count += 1

                    if sample_count == num_sample:
                        # Last input sequence
                        coor_zero_pad = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)
                        coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_zero_pad), dim=0)

                        for f in range(1, seq_len):
                            coor_inpaint = coor_inpaint_buffer[batch_i+b+f, frame_i].sum(0)
                            coor_inpaint /= (seq_len-f)
                            ensemble_i = torch.cat((ensemble_i, i[-1][f].view(1, 1, 2)), dim=0)
                            ensemble_coor_inpaint = torch.cat((ensemble_coor_inpaint, coor_inpaint.view(1, 1, 2)), dim=0)

                # Thresholding
                th_mask = ((ensemble_coor_inpaint[:, :, 0] < COOR_TH) & (ensemble_coor_inpaint[:, :, 1] < COOR_TH))
                ensemble_coor_inpaint[th_mask] = 0.

                # Predict
                tmp_pred = predict(ensemble_i, c_pred=ensemble_coor_inpaint, img_scaler=img_scaler)
                _extend_prediction_dict(inpaint_pred_dict, tmp_pred)

                # Update buffer, keep last predictions for ensemble in next iteration
                coor_inpaint_buffer = coor_inpaint_buffer[-buffer_size:]


    # Write csv file
    pred_dict = inpaint_pred_dict if inpaintnet is not None else tracknet_pred_dict
    if inpaintnet is not None and 'PeakValue' in tracknet_pred_dict:
        pred_dict['PeakValue'] = tracknet_pred_dict['PeakValue']
    write_pred_csv(pred_dict, save_file=out_csv_file)
    if candidate_collector is not None:
        candidate_collector.write(args.candidate_output_path)

    # Write video with predicted coordinates
    if args.output_video:
        write_pred_video(video_file, pred_dict, save_file=out_video_file, traj_len=args.traj_len)

    import gc

    # Delete local variables that may hold GPU memory
    del cap, dataset, data_loader
    del tracknet_pred_dict, pred_dict
    if 'x' in locals(): del x
    if 'y_pred' in locals(): del y_pred
    if 'inpaint_mask' in locals(): del inpaint_mask
    if 'coor_pred' in locals(): del coor_pred
    if 'coor_inpaint' in locals(): del coor_inpaint

    # Clean up memory
    gc.collect()
    torch.cuda.empty_cache()

    print('Done.')

def run_prediction_batch(
    video_files,  # List of video file paths
    tracknet_file='',
    inpaintnet_file='',
    save_dir='pred_result',
    batch_size=16,
    eval_mode='weight',
    output_video=False,
    video_range=None,
    traj_len=8,
    large_video=False,
    max_sample_num=1800,
    reuse_models=None,
    optimized_inference=True,
    chunk_size_frames=4096,
    num_workers=None,
    pin_memory=True
):
    with torch.no_grad():
        args = argparse.Namespace(
            tracknet_file=tracknet_file,
            inpaintnet_file=inpaintnet_file,
            batch_size=batch_size,
            eval_mode=eval_mode,
            video_range=video_range,
            save_dir=save_dir,
            output_video=output_video,
            traj_len=traj_len,
            large_video=large_video,
            max_sample_num=max_sample_num,
            optimized_inference=optimized_inference,
            chunk_size_frames=chunk_size_frames,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        num_workers = _resolve_num_workers(args.num_workers)
        if not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir)

        # Load reusable models
        if reuse_models:
            tracknet = reuse_models['tracknet']
            inpaintnet = reuse_models.get('inpaintnet')
            tracknet_seq_len = reuse_models['tracknet_seq_len']
            inpaintnet_seq_len = reuse_models.get('inpaintnet_seq_len')
            bg_mode = reuse_models['bg_mode']
        else:
            raise ValueError("Reusable models must be provided for batch processing.")

        print(f"[After model] Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"[After model] Reserved:  {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

        # Process each video in the batch
        for video_file in tqdm(video_files, desc="Processing batch of videos"):
            print(f"[After model] Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
            print(f"[After model] Reserved:  {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
            video_name = os.path.basename(video_file).split('.')[0].lower()
            out_csv_file = os.path.join(args.save_dir, f'{video_name}_ball.csv')
            out_video_file = os.path.join(args.save_dir, f'{video_name}.mp4')

            cap = cv2.VideoCapture(video_file)
            w, h = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
            w_scaler, h_scaler = w / WIDTH, h / HEIGHT
            img_scaler = (w_scaler, h_scaler)

            tracknet_pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[], 'Inpaint_Mask':[],
                                'Img_scaler': (w_scaler, h_scaler), 'Img_shape': (w, h)}

            # Test on TrackNet
            tracknet.eval()
            seq_len = tracknet_seq_len
            if args.eval_mode == 'nonoverlap':
                # Create dataset with non-overlap sampling
                if large_video:
                    dataset = Video_IterableDataset(video_file, seq_len=seq_len, sliding_step=seq_len, bg_mode=bg_mode,
                                                    max_sample_num=args.max_sample_num, video_range=video_range)
                    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
                    print(f'Video length: {dataset.video_len}')
                else:
                    # Sample all frames from video
                    frame_list = generate_frames(video_file)
                    dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=seq_len, data_mode='heatmap', bg_mode=bg_mode,
                                                        frame_arr=np.array(frame_list)[:, :, :, ::-1], padding=True)
                    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)

                for step, (i, x) in enumerate(tqdm(data_loader)):
                    x = _to_device_float(x)
                    with torch.no_grad():
                        y_pred = tracknet(x).detach().cpu()

                    # Predict
                    tmp_pred = predict(i, y_pred=y_pred, img_scaler=img_scaler)
                    _extend_prediction_dict(tracknet_pred_dict, tmp_pred)
            elif args.optimized_inference:
                tmp_pred, dataset, data_loader = _run_tracknet_overlap_prediction(
                    video_file=video_file,
                    tracknet=tracknet,
                    seq_len=seq_len,
                    bg_mode=bg_mode,
                    batch_size=args.batch_size,
                    eval_mode=args.eval_mode,
                    img_scaler=img_scaler,
                    video_range=video_range,
                    max_sample_num=args.max_sample_num,
                    chunk_size_frames=args.chunk_size_frames,
                    pin_memory=args.pin_memory,
                )
                _extend_prediction_dict(tracknet_pred_dict, tmp_pred)
            else:
                # Create dataset with overlap sampling for temporal ensemble
                if large_video:
                    dataset = Video_IterableDataset(video_file, seq_len=seq_len, sliding_step=1, bg_mode=bg_mode,
                                                    max_sample_num=args.max_sample_num, video_range=video_range)
                    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
                    video_len = dataset.video_len
                    print(f'Video length: {video_len}')

                else:
                    # Sample all frames from video
                    frame_list = generate_frames(video_file)
                    dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=1, data_mode='heatmap', bg_mode=bg_mode,
                                                        frame_arr=np.array(frame_list)[:, :, :, ::-1])
                    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
                    video_len = len(frame_list)

                # Init prediction buffer params
                num_sample, sample_count = video_len-seq_len+1, 0
                buffer_size = seq_len - 1
                batch_i = torch.arange(seq_len) # [0, 1, 2, 3, 4, 5, 6, 7]
                frame_i = torch.arange(seq_len-1, -1, -1) # [7, 6, 5, 4, 3, 2, 1, 0]
                y_pred_buffer = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
                weight = get_ensemble_weight(seq_len, args.eval_mode)
                for step, (i, x) in enumerate(tqdm(data_loader)):
                    x = _to_device_float(x)
                    b_size, seq_len = i.shape[0], i.shape[1]
                    with torch.no_grad():
                        y_pred = tracknet(x).detach().cpu()

                    y_pred_buffer = torch.cat((y_pred_buffer, y_pred), dim=0)
                    ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
                    ensemble_y_pred = torch.empty((0, 1, HEIGHT, WIDTH), dtype=torch.float32)

                    for b in range(b_size):
                        if sample_count < buffer_size:
                            # Imcomplete buffer
                            y_pred = y_pred_buffer[batch_i+b, frame_i].sum(0) / (sample_count+1)
                        else:
                            # General case
                            y_pred = (y_pred_buffer[batch_i+b, frame_i] * weight[:, None, None]).sum(0)

                        ensemble_i = torch.cat((ensemble_i, i[b][0].reshape(1, 1, 2)), dim=0)
                        ensemble_y_pred = torch.cat((ensemble_y_pred, y_pred.reshape(1, 1, HEIGHT, WIDTH)), dim=0)
                        sample_count += 1

                        if sample_count == num_sample:
                            # Last batch
                            y_zero_pad = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
                            y_pred_buffer = torch.cat((y_pred_buffer, y_zero_pad), dim=0)

                            for f in range(1, seq_len):
                                # Last input sequence
                                y_pred = y_pred_buffer[batch_i+b+f, frame_i].sum(0) / (seq_len-f)
                                ensemble_i = torch.cat((ensemble_i, i[-1][f].reshape(1, 1, 2)), dim=0)
                                ensemble_y_pred = torch.cat((ensemble_y_pred, y_pred.reshape(1, 1, HEIGHT, WIDTH)), dim=0)

                    # Predict
                    tmp_pred = predict(ensemble_i, y_pred=ensemble_y_pred, img_scaler=img_scaler)
                    _extend_prediction_dict(tracknet_pred_dict, tmp_pred)

                    # Update buffer, keep last predictions for ensemble in next iteration
                    y_pred_buffer = y_pred_buffer[-buffer_size:]

            #assert video_len == len(tracknet_pred_dict['Frame']), 'Prediction length mismatch'
            # Test on TrackNetV3 (TrackNet + InpaintNet)
            if inpaintnet is not None:
                inpaintnet.eval()
                seq_len = inpaintnet_seq_len
                tracknet_pred_dict['Inpaint_Mask'] = generate_inpaint_mask(tracknet_pred_dict, th_h=h*0.05)
                inpaint_pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}

                if args.eval_mode == 'nonoverlap':
                    # Create dataset with non-overlap sampling
                    dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=seq_len, data_mode='coordinate', pred_dict=tracknet_pred_dict, padding=True)
                    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)

                    for step, (i, coor_pred, inpaint_mask) in enumerate(tqdm(data_loader)):
                        coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                        with torch.no_grad():
                            coor_inpaint = inpaintnet(coor_pred.to(DEVICE), inpaint_mask.to(DEVICE)).detach().cpu()
                            coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1-inpaint_mask) # replace predicted coordinates with inpainted coordinates

                        # Thresholding
                        th_mask = ((coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH))
                        coor_inpaint[th_mask] = 0.

                        # Predict
                        tmp_pred = predict(i, c_pred=coor_inpaint, img_scaler=img_scaler)
                        _extend_prediction_dict(inpaint_pred_dict, tmp_pred)

                else:
                    # Create dataset with overlap sampling for temporal ensemble
                    dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=1, data_mode='coordinate', pred_dict=tracknet_pred_dict)
                    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
                    weight = get_ensemble_weight(seq_len, args.eval_mode)

                    # Init buffer params
                    num_sample, sample_count = len(dataset), 0
                    buffer_size = seq_len - 1
                    batch_i = torch.arange(seq_len) # [0, 1, 2, 3, 4, 5, 6, 7]
                    frame_i = torch.arange(seq_len-1, -1, -1) # [7, 6, 5, 4, 3, 2, 1, 0]
                    coor_inpaint_buffer = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)

                    for step, (i, coor_pred, inpaint_mask) in enumerate(tqdm(data_loader)):
                        coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                        b_size = i.shape[0]
                        with torch.no_grad():
                            coor_inpaint = inpaintnet(coor_pred.to(DEVICE), inpaint_mask.to(DEVICE)).detach().cpu()
                            coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1-inpaint_mask)

                        # Thresholding
                        th_mask = ((coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH))
                        coor_inpaint[th_mask] = 0.

                        coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_inpaint), dim=0)
                        ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
                        ensemble_coor_inpaint = torch.empty((0, 1, 2), dtype=torch.float32)

                        for b in range(b_size):
                            if sample_count < buffer_size:
                                # Imcomplete buffer
                                coor_inpaint = coor_inpaint_buffer[batch_i+b, frame_i].sum(0)
                                coor_inpaint /= (sample_count+1)
                            else:
                                # General case
                                coor_inpaint = (coor_inpaint_buffer[batch_i+b, frame_i] * weight[:, None]).sum(0)

                            ensemble_i = torch.cat((ensemble_i, i[b][0].view(1, 1, 2)), dim=0)
                            ensemble_coor_inpaint = torch.cat((ensemble_coor_inpaint, coor_inpaint.view(1, 1, 2)), dim=0)
                            sample_count += 1

                            if sample_count == num_sample:
                                # Last input sequence
                                coor_zero_pad = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)
                                coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_zero_pad), dim=0)

                                for f in range(1, seq_len):
                                    coor_inpaint = coor_inpaint_buffer[batch_i+b+f, frame_i].sum(0)
                                    coor_inpaint /= (seq_len-f)
                                    ensemble_i = torch.cat((ensemble_i, i[-1][f].view(1, 1, 2)), dim=0)
                                    ensemble_coor_inpaint = torch.cat((ensemble_coor_inpaint, coor_inpaint.view(1, 1, 2)), dim=0)

                        # Thresholding
                        th_mask = ((ensemble_coor_inpaint[:, :, 0] < COOR_TH) & (ensemble_coor_inpaint[:, :, 1] < COOR_TH))
                        ensemble_coor_inpaint[th_mask] = 0.

                        # Predict
                        tmp_pred = predict(ensemble_i, c_pred=ensemble_coor_inpaint, img_scaler=img_scaler)
                        _extend_prediction_dict(inpaint_pred_dict, tmp_pred)

                        # Update buffer, keep last predictions for ensemble in next iteration
                        coor_inpaint_buffer = coor_inpaint_buffer[-buffer_size:]

            # Write csv file
            pred_dict = inpaint_pred_dict if inpaintnet is not None else tracknet_pred_dict
            if inpaintnet is not None and 'PeakValue' in tracknet_pred_dict:
                pred_dict['PeakValue'] = tracknet_pred_dict['PeakValue']
            write_pred_csv(pred_dict, save_file=out_csv_file)

            # Write video with predicted coordinates
            if args.output_video:
                write_pred_video(video_file, pred_dict, save_file=out_video_file, traj_len=args.traj_len)

            print(f'✅ Finished processing: {video_name}')
