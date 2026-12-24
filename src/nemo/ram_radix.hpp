// Adapted for local text-only testing from 0FL01/GCNStrata D9 (4a228342).
// Compressed token edges borrow immutable IDs from a descendant. Endpoints
// are checkpoint or branch positions; no token copies or suffix hashing.
// Entries must be removed before the corresponding IDs leave the store.
template<class Branch> struct RamRadix {
    using Entry=std::shared_ptr<Branch>;
    struct Node {
        int end=0;
        Branch* sample=nullptr;
        std::map<int,std::unique_ptr<Node>> children;
        std::map<Branch*,size_t> points;
        Branch* representative() const {
            return !points.empty()?points.begin()->first:children.empty()?nullptr:children.begin()->second->sample;
        }
    };
    std::map<std::string,Node> roots;
    static int match(const int* ids,int n,int pos,const Node& child) {
        int last=std::min(n,child.end);
        return std::mismatch(ids+pos,ids+last,child.sample->tokens()+pos).first-ids;
    }
    void insert(const Entry& e) {
        Node* node=&roots[e->space];
        for(size_t i=0;i<e->points.size();++i) {
            int end=e->points[i].pos;
            while(node->end<end) {
                auto& edge=node->children[e->tokens()[node->end]];
                int cut=edge?match(e->tokens(),end,node->end,*edge):end;
                if(!edge || cut<edge->end) {
                    auto split=std::make_unique<Node>();
                    split->end=cut; split->sample=e.get();
                    if(edge) {
                        int key=edge->sample->tokens()[cut];
                        split->children.emplace(key,std::move(edge));
                    }
                    edge=std::move(split);
                }
                node=edge.get();
            }
            node->points.emplace(e.get(),i);
        }
    }
    void erase(const Entry& e) {
        auto root=roots.find(e->space);
        auto* node=&root->second;
        std::vector<Node*> path;
        while(node->end<e->n) {
            path.push_back(node);
            node=node->children.at(e->tokens()[node->end]).get();

        }
        while(!path.empty()) {
            auto parent=path.back(); path.pop_back();
            int key=e->tokens()[parent->end];
            auto& edge=parent->children.at(key);
            edge->points.erase(e.get());
            edge->sample=edge->representative();
            if(!edge->sample) parent->children.erase(key);
            else if(edge->points.empty() && edge->children.size()==1) {
                auto child=std::move(edge->children.begin()->second);
                edge=std::move(child);
            }
        }
        if(root->second.children.empty()) roots.erase(root);
    }
    struct Match { int common=0; Branch* parent=nullptr; Branch* donor=nullptr; size_t index=0; };
    Match find(const std::string& space,const std::vector<int>& ids) const {
        Match result;
        auto root=roots.find(space);
        if(root==roots.end()) return result;
        auto node=&root->second;
        while(result.common<int(ids.size())) {
            auto it=node->children.find(ids[result.common]);
            if(it==node->children.end()) break;
            node=it->second.get();
            result.common=match(ids.data(),ids.size(),result.common,*node);
            result.parent=node->sample;
            if(result.common<node->end) break;
            if(!node->points.empty()) {
                result.donor=node->points.begin()->first;
                result.index=node->points.begin()->second;
            }
        }
        return result;
    }
};
