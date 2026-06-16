
import numpy as np
import torch



def get_edge_list(faces):
    faces=faces.unsqueeze(0)
 
    edges_list = [faces[..., 0:2],
                  faces[..., 1:3],
                  torch.stack([faces[..., 2], faces[..., 0]], dim=-1)]
    edges = torch.cat(edges_list, dim=1)

    # those edges are sometimes duplicated (within the mesh) and sometimes
    # single (at the mesh boundary).
    # sort & pack edges as single tf.int64
    receivers = edges.min(dim=-1)[0]
    senders = edges.max(dim=-1)[0]


    packed_edges = torch.stack([senders, receivers], dim=-1)
    unique_edges = torch.unique(packed_edges, dim=1)

    sortvals = unique_edges[..., 0] * 10000 + unique_edges[..., 1]
    sort_idx = torch.sort(sortvals, dim=1).indices[0]
    unique_edges = unique_edges[:, sort_idx]
    # senders, receivers = torch.unbind(unique_edges, dim=-1)

  
    # all_senders = torch.cat([senders, receivers], dim=0)
    # all_receivers = torch.cat([receivers, senders], dim=0)

    # edges = torch.cat([all_senders.unsqueeze(0), all_receivers.unsqueeze(0)], dim=0)
    return unique_edges.squeeze(0)

def find_edges(indices, remove_duplicates=True):
    # Extract the three edges (in terms of vertex indices) for each face 
    # edges_0 = [f0_e0, ..., fN_e0]
    # edges_1 = [f0_e1, ..., fN_e1]
    # edges_2 = [f0_e2, ..., fN_e2]
    edges_0 = torch.index_select(indices, 1, torch.tensor([0,1], device=indices.device))
    edges_1 = torch.index_select(indices, 1, torch.tensor([1,2], device=indices.device))
    edges_2 = torch.index_select(indices, 1, torch.tensor([2,0], device=indices.device))

    # Merge the into one tensor so that the three edges of one face appear sequentially
    # edges = [f0_e0, f0_e1, f0_e2, ..., fN_e0, fN_e1, fN_e2]
    edges = torch.cat([edges_0, edges_1, edges_2], dim=1).view(indices.shape[0] * 3, -1)

    if remove_duplicates:
        edges, _ = torch.sort(edges, dim=1)
        edges = torch.unique(edges, dim=0)

    return edges

def find_connected_faces(indices):
    edges = find_edges(indices, remove_duplicates=False)
    # breakpoint()
    # Make sure that two edges that share the same vertices have the vertex ids appear in the same order
    edges, _ = torch.sort(edges, dim=1)

    # Now find edges that share the same vertices and make sure there are only manifold edges
    _, inverse_indices, counts = torch.unique(edges, dim=0, sorted=False, return_inverse=True, return_counts=True)
    assert counts.max() == 2

    # We now create a tensor that contains corresponding faces.
    # If the faces with ids fi and fj share the same edge, the tensor contains them as
    # [..., [fi, fj], ...]
    face_ids = torch.arange(indices.shape[0])               
    face_ids = torch.repeat_interleave(face_ids, 3, dim=0) # Tensor with the face id for each edge

    face_correspondences = torch.zeros((counts.shape[0], 2), dtype=torch.int64)
    face_correspondences_indices = torch.zeros(counts.shape[0], dtype=torch.int64)
 
    # ei = edge index
    for ei, ei_unique in enumerate(list(inverse_indices.cpu().numpy())):
        face_correspondences[ei_unique, face_correspondences_indices[ei_unique]] = face_ids[ei] 
        face_correspondences_indices[ei_unique] += 1
    
    return face_correspondences[counts.to(face_correspondences.device) == 2].to(indices.device)

