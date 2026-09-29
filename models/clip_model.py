import torch


def _feature_tensor(features):
    """Support both tensor outputs and Transformers model-output objects."""

    if hasattr(features, "pooler_output"):
        return features.pooler_output
    if isinstance(features, (tuple, list)):
        return features[0]
    return features

def clip_forward(device, clip_model, embedding_dim, text_input_ids=None, text_attention_mask=None, image_pixel_values=None):
    def encode_text(input_ids, attention_mask):
        with torch.no_grad():
            text_embedding = _feature_tensor(
                clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            )
        return text_embedding

    def encode_image(pixel_values):
        with torch.no_grad():
            image_embedding = _feature_tensor(
                clip_model.get_image_features(pixel_values=pixel_values)
            )
        return image_embedding

    if text_input_ids is not None and text_attention_mask is not None:
        text_embedding = encode_text(text_input_ids, text_attention_mask)
    else:
        text_embedding = torch.zeros((image_pixel_values.shape[0], embedding_dim), device=device)

    if image_pixel_values is not None:
        image_embedding = encode_image(image_pixel_values)
    else:
        image_embedding = torch.zeros((text_input_ids.shape[0], embedding_dim), device=device)

    return text_embedding, image_embedding
